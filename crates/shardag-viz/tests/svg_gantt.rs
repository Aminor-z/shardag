use std::time::Duration;

use shardag_exec::{
    ComputeSpan, DagRunner, ExternalSpan, RunOptions, TaskTiming, WorkerPhase, WorkerSpan,
};
use shardag_graph::{DagBuilder, DeviceClass, TaskId, output};
use shardag_plan::CompiledDag;
use shardag_viz::{DagParallelStats, DagTimeline, SvgOptions, render_run_svg, render_timeline_svg};

fn timing(id: TaskId, worker: usize, start_ms: u64, duration_ms: u64) -> TaskTiming {
    TaskTiming {
        id,
        worker,
        started_at: Duration::from_millis(start_ms),
        duration: Duration::from_millis(duration_ms),
        wait: Duration::ZERO,
    }
}

#[test]
fn cpu_only_timeline_renders_valid_svg_with_critical_path_and_legend() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 1, 10, 8),
    ];
    let mut timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(18)).expect("timeline");
    timeline.tasks[0].name = Some("physics_step".to_string());
    timeline.tasks[1].name = Some("render_prep".to_string());

    let options = SvgOptions::new()
        .with_title("CPU Frame")
        .with_critical_path(vec!["physics_step".to_string(), "render_prep".to_string()])
        .with_dependencies(vec![(TaskId::new(0), TaskId::new(1))])
        .with_width(1400.0);

    let svg = timeline.to_svg(&options);
    assert!(svg.starts_with("<svg "));
    assert!(svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("CPU Frame"));
    assert!(svg.contains("DAG CPU workers"));
    assert!(svg.contains("physics_step"));
    assert!(svg.contains("render_prep"));
    assert!(svg.contains("class=\"critical\""));
    assert!(svg.contains("class=\"dep-critical\""));
    assert!(svg.contains("class=\"legend-panel\""));
    assert!(!svg.contains("NaN"));
    assert!(!svg.contains("Compute shards"));
    assert!(!svg.contains("External devices"));
}

#[test]
fn three_lane_timeline_renders_all_tracks_failure_style_and_escaped_xml() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 1, 2, 12),
    ];
    let mut timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(20)).expect("timeline");
    timeline.tasks[0].name = Some("<tag>&\"name\"".to_string());
    timeline.tasks[1].name = Some("gpu_dispatch_日本語".to_string());

    let external_spans = vec![
        ExternalSpan {
            task: TaskId::new(1),
            class: DeviceClass::Gpu,
            submitted_at: Duration::from_millis(4),
            started_at: Some(Duration::from_millis(7)),
            completed_at: Duration::from_millis(16),
            woken_at: Duration::from_millis(18),
            succeeded: true,
        },
        ExternalSpan {
            task: TaskId::new(0),
            class: DeviceClass::DiskIo,
            submitted_at: Duration::from_millis(5),
            started_at: None,
            completed_at: Duration::from_millis(14),
            woken_at: Duration::from_millis(17),
            succeeded: false,
        },
    ];
    timeline = timeline.with_external_spans(&external_spans);

    let compute_spans = vec![
        ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: None,
            start: Duration::from_millis(1),
            end: Duration::from_millis(5),
        },
        ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 1,
            worker: Some(0),
            start: Duration::from_millis(1),
            end: Duration::from_millis(8),
        },
    ];

    let options = SvgOptions::new()
        .with_title("3-Lane <Hetero> & \"Compute\"")
        .with_compute_spans(compute_spans)
        .with_dependencies(vec![(TaskId::new(0), TaskId::new(1))])
        .with_all_dependencies(true);

    let svg = render_timeline_svg(&timeline, &options);
    assert!(svg.starts_with("<svg "));
    assert!(svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("DAG CPU workers"));
    assert!(svg.contains("Compute shards"));
    assert!(svg.contains("External devices (hetero)"));
    assert!(svg.contains("External device totals"));
    assert!(svg.contains("GPU"));
    assert!(svg.contains("DiskIo"));
    assert!(svg.contains("class=\"ext-queue\""));
    assert!(svg.contains("class=\"ext-service-gpu\""));
    assert!(svg.contains("class=\"ext-failed\""));
    assert!(svg.contains("class=\"ext-wake\""));
    assert!(svg.contains("&lt;tag&gt;&amp;&quot;name&quot;"));
    assert!(!svg.contains("<tag>&\"name\""));
    assert!(svg.contains("3-Lane &lt;Hetero&gt; &amp; &quot;Compute&quot;"));
    assert!(svg.contains("gpu_dispatch_日本語"));
    assert!(!svg.contains("NaN"));
}

#[test]
fn empty_timeline_renders_cleanly_without_panic_or_nan() {
    let timeline = DagTimeline::default();
    assert_eq!(timeline.elapsed, Duration::ZERO);

    let svg = render_timeline_svg(&timeline, &SvgOptions::new());
    assert!(svg.starts_with("<svg "));
    assert!(svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("no spans recorded"));
    assert!(!svg.contains("NaN"));
    assert!(!svg.contains("inf"));

    let stats = timeline.external_trace_stats();
    assert_eq!(stats.total_spans, 0);
    assert!(stats.by_class.is_empty());
}

#[test]
fn external_trace_stats_aggregates_queue_service_wake_and_outcomes() {
    let timings = vec![timing(TaskId::new(0), 0, 0, 5)];
    let spans = vec![
        ExternalSpan {
            task: TaskId::new(0),
            class: DeviceClass::Gpu,
            submitted_at: Duration::from_millis(2),
            started_at: Some(Duration::from_millis(5)), // queue = 3ms
            completed_at: Duration::from_millis(12),    // service = 7ms
            woken_at: Duration::from_millis(14),        // wake = 2ms, total = 12ms
            succeeded: true,
        },
        ExternalSpan {
            task: TaskId::new(1),
            class: DeviceClass::Gpu,
            submitted_at: Duration::from_millis(10),
            started_at: Some(Duration::from_millis(14)), // queue = 4ms
            completed_at: Duration::from_millis(19),     // service = 5ms
            woken_at: Duration::from_millis(25),         // wake = 6ms, total = 15ms
            succeeded: false,
        },
        ExternalSpan {
            task: TaskId::new(2),
            class: DeviceClass::DiskIo,
            submitted_at: Duration::from_millis(1),
            started_at: None,                       // queue = 0ms
            completed_at: Duration::from_millis(6), // service = 5ms
            woken_at: Duration::from_millis(8),     // wake = 2ms, total = 7ms
            succeeded: true,
        },
    ];

    let timeline = DagTimeline::from_timings(&timings, Duration::from_millis(5))
        .expect("timeline")
        .with_external_spans(&spans);
    // Elapsed extended to cover woken_at = 25ms.
    assert_eq!(timeline.elapsed, Duration::from_millis(25));

    let stats = timeline.external_trace_stats();
    assert_eq!(stats.total_spans, 3);
    assert_eq!(stats.total_queue_wait, Duration::from_millis(7));
    assert_eq!(stats.total_device_service, Duration::from_millis(17));
    assert_eq!(stats.total_wake_delay, Duration::from_millis(10));
    assert_eq!(stats.total_duration, Duration::from_millis(34));
    assert_eq!(stats.by_class.len(), 2);

    let gpu = &stats.by_class[0];
    assert_eq!(gpu.class, DeviceClass::Gpu);
    assert_eq!(gpu.count, 2);
    assert_eq!(gpu.succeeded, 1);
    assert_eq!(gpu.failed, 1);
    assert_eq!(gpu.queue_wait, Duration::from_millis(7));
    assert_eq!(gpu.device_service, Duration::from_millis(12));
    assert_eq!(gpu.wake_delay, Duration::from_millis(8));
    assert_eq!(gpu.total, Duration::from_millis(27));

    let disk = &stats.by_class[1];
    assert_eq!(disk.class, DeviceClass::DiskIo);
    assert_eq!(disk.count, 1);
    assert_eq!(disk.succeeded, 1);
    assert_eq!(disk.failed, 0);
    assert_eq!(disk.queue_wait, Duration::ZERO);
    assert_eq!(disk.device_service, Duration::from_millis(5));
    assert_eq!(disk.wake_delay, Duration::from_millis(2));
    assert_eq!(disk.total, Duration::from_millis(7));
}

#[test]
fn svg_options_from_dag_extracts_dependencies() {
    let mut builder = DagBuilder::new();
    let a = builder.add("A", |_| Ok(output(1u32)));
    let b = builder.add_with_deps("B", &[a], |_| Ok(output(2u32)));
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let timings = vec![timing(a, 0, 0, 5), timing(b, 0, 5, 5)];
    let stats = DagParallelStats::from_timings(&timings, &[a, b], Duration::from_millis(10), 1, 1)
        .expect("stats");
    let opts = SvgOptions::from_dag(&compiled, &stats);
    assert_eq!(opts.dependencies, vec![(a, b)]);
    assert_eq!(opts.stats, Some(stats));
    assert_eq!(opts.width, 1800.0);
}

#[test]
fn shortcut_edge_on_critical_path_is_not_highlighted_red() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 5),
        timing(TaskId::new(1), 0, 5, 5),
        timing(TaskId::new(2), 0, 10, 5),
    ];
    let mut timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(15)).expect("timeline");
    timeline.tasks[0].name = Some("a".to_string());
    timeline.tasks[1].name = Some("b".to_string());
    timeline.tasks[2].name = Some("c".to_string());

    let options = SvgOptions::new()
        .with_critical_path_ids(vec![TaskId::new(0), TaskId::new(1), TaskId::new(2)])
        .with_critical_path(vec!["a".into(), "b".into(), "c".into()])
        .with_dependencies(vec![
            (TaskId::new(0), TaskId::new(1)),
            (TaskId::new(1), TaskId::new(2)),
            (TaskId::new(0), TaskId::new(2)),
        ])
        .with_all_dependencies(true);

    let svg = render_timeline_svg(&timeline, &options);
    assert!(svg.contains(
        r#"class="dep-critical" marker-end="url(#dep-arrow-critical)"><title>a → b</title>"#
    ));
    assert!(svg.contains(
        r#"class="dep-critical" marker-end="url(#dep-arrow-critical)"><title>b → c</title>"#
    ));
    assert!(svg.contains(r#"class="dep" marker-end="url(#dep-arrow)"><title>a → c</title>"#));
    assert!(!svg.contains(
        r#"class="dep-critical" marker-end="url(#dep-arrow-critical)"><title>a → c</title>"#
    ));
}

#[test]
fn multi_attempt_tasks_render_valid_arrows_and_narrow_labels_without_overflow() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 4),
        timing(TaskId::new(0), 1, 8, 4),
        timing(TaskId::new(1), 0, 14, 10),
    ];
    let mut timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(24)).expect("timeline");
    for task in &mut timeline.tasks {
        task.name = Some(if task.id == TaskId::new(0) {
            "very_long_yielded_task_name".to_string()
        } else {
            "downstream".to_string()
        });
    }
    let options = SvgOptions::new()
        .with_dependencies(vec![(TaskId::new(0), TaskId::new(1))])
        .with_all_dependencies(true)
        .with_width(640.0);
    let svg = render_timeline_svg(&timeline, &options);
    assert!(svg.contains("attempt 1/2"));
    assert!(svg.contains("attempt 2/2"));
    // Arrow must leave worker 1 (last attempt of task 0) and enter worker 0 (task 1).
    assert!(svg.contains("very_long_yielded_task_name → downstream"));
    assert!(!svg.contains("NaN"));
}

#[test]
fn overlapping_external_and_compute_spans_expand_subrows() {
    let timings = vec![timing(TaskId::new(0), 0, 0, 20)];
    let external_spans = vec![
        ExternalSpan {
            task: TaskId::new(0),
            class: DeviceClass::Gpu,
            submitted_at: Duration::from_millis(1),
            started_at: Some(Duration::from_millis(2)),
            completed_at: Duration::from_millis(10),
            woken_at: Duration::from_millis(11),
            succeeded: true,
        },
        ExternalSpan {
            task: TaskId::new(0),
            class: DeviceClass::Gpu,
            submitted_at: Duration::from_millis(3),
            started_at: Some(Duration::from_millis(4)),
            completed_at: Duration::from_millis(12),
            woken_at: Duration::from_millis(13),
            succeeded: true,
        },
    ];
    let compute_spans = vec![
        ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: Some(0),
            start: Duration::from_millis(2),
            end: Duration::from_millis(10),
        },
        ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 1,
            shard: 1,
            worker: Some(0),
            start: Duration::from_millis(4),
            end: Duration::from_millis(12),
        },
    ];
    let timeline = DagTimeline::from_timings(&timings, Duration::from_millis(20))
        .expect("timeline")
        .with_external_spans(&external_spans);
    let options = SvgOptions::new().with_compute_spans(compute_spans);
    let svg = render_timeline_svg(&timeline, &options);
    // Two overlapping GPU spans expand lane height from 24 to 6 + 2 * 19 = 44.
    assert!(svg.contains(r#"height="44.0" class="ext-lane""#));
    // Two overlapping compute spans expand lane height from 24 to 6 + 2 * 15 = 36.
    assert!(svg.contains(r#"height="36.0" class="compute-lane""#));
    // External service tooltip contains started/completed timestamps.
    assert!(svg.contains("started=2.000ms completed=10.000ms"));
    // External device totals include avg/max/% elapsed.
    assert!(svg.contains("avg "));
    assert!(svg.contains("max "));
    assert!(svg.contains("% elapsed"));
}

#[test]
fn worker_phase_totals_wrap_and_hide_zero_phases() {
    let timings = vec![timing(TaskId::new(0), 0, 0, 5)];
    let spans = vec![
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::ReadyScan,
            start: Duration::ZERO,
            end: Duration::from_millis(1),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Claim,
            start: Duration::from_millis(1),
            end: Duration::from_millis(2),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Dispatch,
            start: Duration::from_millis(2),
            end: Duration::from_millis(3),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::LockWait,
            start: Duration::from_millis(3),
            end: Duration::from_millis(4),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Finalize,
            start: Duration::from_millis(4),
            end: Duration::from_millis(5),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Lease,
            start: Duration::from_millis(5),
            end: Duration::from_millis(6),
        },
    ];
    let timeline = DagTimeline::from_timings(&timings, Duration::from_millis(10))
        .expect("timeline")
        .with_worker_spans(&spans);
    let options = SvgOptions::new().with_width(500.0);
    let svg = render_timeline_svg(&timeline, &options);
    assert!(svg.contains("Worker phase totals"));
    // Zero-duration phases like skip? or probe must be hidden.
    assert!(!svg.contains("skip? 0ms"));
    assert!(!svg.contains("probe 0ms"));
    // Wrapped across multiple <text> lines inside the summary section.
    let after_section = svg
        .split("Worker phase totals")
        .nth(1)
        .expect("summary section");
    let text_lines = after_section.matches("<text ").count();
    assert!(
        text_lines >= 3,
        "expected wrapped worker phase lines, got {text_lines}"
    );
}

#[test]
fn from_run_and_render_run_svg_emit_utilization_summary() {
    let mut builder = DagBuilder::new();
    let a = builder.add("A", |_| {
        std::thread::sleep(Duration::from_millis(2));
        Ok(output(1u32))
    });
    let b = builder.add_with_deps("B", &[a], |_| {
        std::thread::sleep(Duration::from_millis(2));
        Ok(output(2u32))
    });
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let runner = DagRunner::profiled(2).unwrap();
    let report = runner
        .run_compiled_with(
            &compiled,
            RunOptions {
                collect_timings: true,
                ..RunOptions::default()
            },
        )
        .expect("run");

    let opts = SvgOptions::from_run(&compiled, &report);
    assert!(opts.stats.is_some());
    assert_eq!(opts.dependencies, vec![(a, b)]);
    assert!(!opts.critical_path_ids.is_empty());

    let svg =
        render_run_svg(&report, &compiled, Vec::new(), Some("Run Summary Test")).expect("svg");
    assert!(svg.contains("Run Summary Test"));
    assert!(svg.contains("util "));
    assert!(svg.contains("conc "));
    assert!(svg.contains("speedup "));
    assert!(svg.contains("crit "));
    assert!(svg.contains("legend-swatch ext-service-gpu"));
    assert!(svg.contains("legend-swatch compute-0"));
    assert!(svg.contains("legend-swatch compute-1"));
    assert!(!svg.contains("NaN"));
}

#[test]
fn worker_compute_phase_avoids_duplicate_borrowed_rects() {
    let timings = vec![timing(TaskId::new(0), 0, 0, 10)];
    let worker_spans = vec![WorkerSpan {
        worker: 0,
        phase: WorkerPhase::Compute,
        start: Duration::from_millis(2),
        end: Duration::from_millis(6),
    }];
    let compute_spans = vec![ComputeSpan {
        job_id: None,
        parent: Some(0),
        lane: 0,
        shard: 0,
        worker: Some(0),
        start: Duration::from_millis(2),
        end: Duration::from_millis(6),
    }];
    let timeline = DagTimeline::from_timings(&timings, Duration::from_millis(10))
        .expect("timeline")
        .with_worker_spans(&worker_spans);
    let options = SvgOptions::new().with_compute_spans(compute_spans);
    let svg = render_timeline_svg(&timeline, &options);
    assert_eq!(svg.matches(r#"class="borrowed""#).count(), 1);
    assert!(!svg.contains("borrowed by compute"));
    assert!(svg.contains("worker 0 compute"));
}

#[test]
fn svg_hint_suffix_escapes_task_names_and_handles_large_mean_counts() {
    use shardag_viz::profile::DagGroupStats;

    let mean_stats = DagGroupStats {
        name: "grp".to_string(),
        tasks: 1,
        runs: 1u64 << 32,
        skipped: 0,
        failed: 0,
        critical_hits: 0,
        total: Duration::from_secs(1u64 << 32),
        max: Duration::from_secs(1),
        max_wait: Duration::ZERO,
    };
    assert_eq!(mean_stats.mean(), Duration::from_secs(1));

    let timings = vec![shardag_exec::TaskTiming {
        id: TaskId::new(0),
        worker: 0,
        started_at: Duration::ZERO,
        duration: Duration::from_millis(10),
        wait: Duration::ZERO,
    }];
    let mut timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(10)).expect("timeline");
    timeline.tasks[0].name = Some("map<T>&eval".to_string());
    let compute_spans = vec![
        ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: Some(0),
            start: Duration::from_millis(1),
            end: Duration::from_millis(2),
        },
        ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 1,
            worker: Some(1),
            start: Duration::from_millis(1),
            end: Duration::from_millis(6),
        },
    ];
    let svg = render_timeline_svg(
        &timeline,
        &SvgOptions::new()
            .with_stats(
                DagParallelStats::from_timings(&timings, &[], Duration::from_millis(10), 2, 1)
                    .expect("stats"),
            )
            .with_compute_spans(compute_spans),
    );
    assert!(
        svg.contains("map&lt;T&gt;&amp;eval"),
        "expected XML-escaped hint label"
    );
    assert!(
        !svg.contains("map<T>&eval"),
        "raw XML chars must not appear"
    );
}

#[test]
fn mixed_worker_compute_phases_and_overlapping_critical_edge_render_accurately() {
    // Worker 0 has explicit WorkerPhase::Compute; worker 1 does NOT and falls back to ComputeSpan.
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 1, 5, 15), // overlaps task 0
    ];
    let worker_spans = vec![WorkerSpan {
        worker: 0,
        phase: WorkerPhase::Compute,
        start: Duration::from_millis(1),
        end: Duration::from_millis(4),
    }];
    let compute_spans = vec![
        ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: Some(0),
            start: Duration::from_millis(1),
            end: Duration::from_millis(4),
        },
        ComputeSpan {
            job_id: None,
            parent: Some(1),
            lane: 0,
            shard: 1,
            worker: Some(1),
            start: Duration::from_millis(6),
            end: Duration::from_millis(9),
        },
    ];
    let timeline = DagTimeline::from_timings(&timings, Duration::from_millis(15))
        .expect("timeline")
        .with_worker_spans(&worker_spans);
    let options = SvgOptions::new()
        .with_compute_spans(compute_spans)
        .with_dependencies(vec![(TaskId::new(0), TaskId::new(1))])
        .with_critical_path_ids(vec![TaskId::new(0), TaskId::new(1)]);
    let svg = render_timeline_svg(&timeline, &options);
    assert!(svg.contains("worker 0 compute"));
    assert!(svg.contains("worker 1 borrowed by compute"));
    assert!(
        svg.contains(r#"class="dep-critical""#),
        "critical edge must remain visible even when target.start < source.end"
    );
}

#[test]
fn audit2_batch2_parent_overlap_mixed_job_id_inverted_span_and_yield_segments() {
    use shardag_viz::summarize_compute_trace;

    // 1. Overlapping attempts: span at 12ms belongs to attempt [0, 20] on worker 0,
    //    not attempt [5, 10] on worker 1.
    let overlap_timings = vec![
        timing(TaskId::new(0), 0, 0, 20),
        timing(TaskId::new(0), 1, 5, 5),
    ];
    let overlap_timeline =
        DagTimeline::from_timings(&overlap_timings, Duration::from_millis(20)).expect("timeline");
    let overlap_svg = render_timeline_svg(
        &overlap_timeline,
        &SvgOptions::new().with_compute_spans(vec![ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: None,
            start: Duration::from_millis(12),
            end: Duration::from_millis(15),
        }]),
    );
    assert!(overlap_svg.contains("worker 0 borrowed by compute"));
    assert!(!overlap_svg.contains("worker 1 borrowed by compute"));

    // 2. Mixed job_id: Some/None in render_run_svg excludes untagged None spans.
    let mut builder = DagBuilder::new();
    builder.add("only", |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let runner = DagRunner::profiled(1).unwrap();
    let report = runner
        .run_compiled_with(
            &compiled,
            RunOptions {
                collect_timings: true,
                ..RunOptions::default()
            },
        )
        .expect("run");
    let mixed_svg = render_run_svg(
        &report,
        &compiled,
        vec![
            ComputeSpan {
                job_id: Some(report.job_id()),
                parent: Some(0),
                lane: 0,
                shard: 0,
                worker: Some(0),
                start: Duration::ZERO,
                end: Duration::from_millis(1),
            },
            ComputeSpan {
                job_id: None,
                parent: Some(0),
                lane: 0,
                shard: 1,
                worker: Some(0),
                start: Duration::ZERO,
                end: Duration::from_millis(2),
            },
        ],
        None,
    )
    .expect("svg");
    assert!(mixed_svg.contains("1 compute shards"));

    // 3. Inverted ComputeSpan ignored by summarize_compute_trace.
    let stats = summarize_compute_trace(&[ComputeSpan {
        job_id: None,
        parent: Some(0),
        lane: 0,
        shard: 0,
        worker: Some(0),
        start: Duration::from_millis(10),
        end: Duration::from_millis(5),
    }]);
    assert!(stats.is_empty());

    // 4. `push_segment` preserves active_workers change across yielded slices.
    let yield_timings = vec![
        timing(TaskId::new(0), 0, 0, 5),
        timing(TaskId::new(0), 1, 5, 5),
    ];
    let yield_tl =
        DagTimeline::from_timings(&yield_timings, Duration::from_millis(10)).expect("timeline");
    assert_eq!(yield_tl.segments.len(), 2);
    assert_eq!(yield_tl.active_workers_at(Duration::from_millis(2)), &[0]);
    assert_eq!(yield_tl.active_workers_at(Duration::from_millis(7)), &[1]);
}

#[test]
fn audit3a_partial_explicit_subtraction_imbalance_f64_and_inverted_external() {
    use shardag_viz::summarize_compute_trace;

    // 1. Partial explicit Task span [2, 4] inside [0, 10] preserves [0, 2] and [4, 10].
    let tl = DagTimeline::from_timings(
        &[timing(TaskId::new(0), 0, 0, 10)],
        Duration::from_millis(10),
    )
    .expect("tl")
    .with_worker_spans(&[WorkerSpan {
        worker: 0,
        phase: WorkerPhase::Task,
        start: Duration::from_millis(2),
        end: Duration::from_millis(4),
    }]);
    assert_eq!(tl.worker_trace_stats().unaccounted_spans, 0);

    // 2. ComputeParentStats::imbalance uses f64 mean instead of truncating to 1ns.
    let imb = summarize_compute_trace(&[
        ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: Some(0),
            start: Duration::from_nanos(0),
            end: Duration::from_nanos(1),
        },
        ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 1,
            worker: Some(1),
            start: Duration::from_nanos(0),
            end: Duration::from_nanos(2),
        },
    ]);
    assert!((imb[0].imbalance - (2.0 / 1.5)).abs() < 1e-4, "{imb:?}");

    // 3. Inverted ExternalSpan timestamps normalize additively without panicking.
    let ext_tl = DagTimeline::from_timings(
        &[timing(TaskId::new(0), 0, 0, 10)],
        Duration::from_millis(10),
    )
    .expect("tl")
    .with_external_spans(&[ExternalSpan {
        task: TaskId::new(0),
        class: DeviceClass::Gpu,
        submitted_at: Duration::from_millis(5),
        started_at: Some(Duration::from_millis(10)),
        completed_at: Duration::from_millis(8),
        woken_at: Duration::from_millis(8),
        succeeded: true,
    }]);
    let ext_stats = ext_tl.external_trace_stats();
    assert_eq!(
        ext_stats.total_queue_wait + ext_stats.total_device_service + ext_stats.total_wake_delay,
        ext_stats.total_duration
    );

    // 4. Track 2 skips inverted ComputeSpan (end <= start).
    let svg = render_timeline_svg(
        &tl,
        &SvgOptions::new().with_compute_spans(vec![ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: Some(0),
            start: Duration::from_millis(8),
            end: Duration::from_millis(3),
        }]),
    );
    assert!(!svg.contains("start=8.000ms end=3.000ms"));
}

#[test]
fn audit4_utilization_merges_overlaps_inverted_track2_omitted_and_wake_tooltip_normalized() {
    // 1. Overlapping tasks on worker 0 must merge before computing worker_utilization.
    let overlapping = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 0, 0, 10),
    ];
    let stats = DagParallelStats::from_timings(&overlapping, &[], Duration::from_millis(10), 1, 1)
        .expect("stats");
    assert!(
        (stats.worker_utilization - 1.0).abs() < 1e-6,
        "utilization must not exceed 1.0: {}",
        stats.worker_utilization
    );

    // 2. Track 2 omits inverted ComputeSpan entirely (no empty Compute section).
    let tl = DagTimeline::from_timings(
        &[timing(TaskId::new(0), 0, 0, 10)],
        Duration::from_millis(10),
    )
    .expect("tl");
    let svg_inv = render_timeline_svg(
        &tl,
        &SvgOptions::new().with_compute_spans(vec![ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: Some(0),
            start: Duration::from_millis(8),
            end: Duration::from_millis(3),
        }]),
    );
    assert!(!svg_inv.contains("Compute shards"));
    assert!(svg_inv.contains("0 compute shards"));

    // 3. Track 3 wake_delay tooltip formats normalized completed/woken timestamps.
    let ext_tl = tl.with_external_spans(&[ExternalSpan {
        task: TaskId::new(0),
        class: DeviceClass::Gpu,
        submitted_at: Duration::from_millis(5),
        started_at: Some(Duration::from_millis(6)),
        completed_at: Duration::from_millis(4), // inverted -> normalized to submitted_at (5ms)
        woken_at: Duration::from_millis(8),
        succeeded: true,
    }]);
    let ext_svg = render_timeline_svg(&ext_tl, &SvgOptions::new());
    assert!(
        ext_svg.contains("completed=5.000ms woken=8.000ms delay=3.000ms"),
        "wake_delay tooltip must use normalized completed/woken timestamps: {ext_svg}"
    );
}

#[test]
fn audit5_parallel_profile_uses_merged_cpu_busy_and_svg_includes_idle_workers() {
    use shardag_viz::{DagParallelProfile, render_run_svg_with_workers};

    // 1. Overlapping tasks on worker 0: DagParallelProfile::snapshot() matches DagParallelStats.
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 0, 0, 10),
        timing(TaskId::new(2), 1, 0, 10),
    ];
    let stats = DagParallelStats::from_timings(&timings, &[], Duration::from_millis(10), 3, 3)
        .expect("stats");
    let mut profile = DagParallelProfile::new(8);
    profile.record_stats(&stats);
    let snap = profile.snapshot();
    assert!(
        (snap.worker_utilization - stats.worker_utilization).abs() < 1e-6,
        "snapshot util {} != stats util {}",
        snap.worker_utilization,
        stats.worker_utilization
    );
    assert!(
        (snap.serial_fraction - stats.serial_fraction).abs() < 1e-6,
        "snapshot serial {} != stats serial {}",
        snap.serial_fraction,
        stats.serial_fraction
    );
    let sum = snap.worker_utilization + snap.scheduler_idle_ratio + snap.low_parallelism_ratio;
    assert!((sum - 1.0).abs() < 1e-5, "ratios must sum to 1.0: {sum}");

    // 2. render_run_svg_with_workers renders idle worker lanes matching stats.workers.
    let mut builder = DagBuilder::new();
    builder.add("solo", |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let runner = DagRunner::profiled(1).unwrap();
    let report = runner
        .run_compiled_with(
            &compiled,
            RunOptions {
                collect_timings: true,
                ..RunOptions::default()
            },
        )
        .expect("run");
    let svg = render_run_svg_with_workers(&report, &compiled, 4, Vec::new(), None).expect("svg");
    assert!(svg.contains("4 DAG workers"), "header must show 4 workers");
    assert!(svg.contains("worker 3"), "idle worker 3 lane must render");
}

#[test]
fn audit6_unnamed_critical_arrows_trailing_segments_inverted_empty_and_external_only_workers() {
    use shardag_viz::render_run_svg_with_workers;

    // 1. Unnamed tasks match critical_path ["task#0", "task#1"] on dependency arrows.
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 5),
        timing(TaskId::new(1), 1, 5, 5),
    ];
    let tl = DagTimeline::from_timings(&timings, Duration::from_millis(10)).expect("tl");
    let svg = render_timeline_svg(
        &tl,
        &SvgOptions::new()
            .with_dependencies(vec![(TaskId::new(0), TaskId::new(1))])
            .with_critical_path(vec!["task#0".to_string(), "task#1".to_string()]),
    );
    assert!(svg.contains(r#"class="dep-critical""#));
    assert!(svg.contains("task#0 → task#1"));

    // 2. with_external_spans extends segments so idle_time/histogram match elapsed.
    let ext_tl = tl.with_external_spans(&[ExternalSpan {
        task: TaskId::new(0),
        class: DeviceClass::Gpu,
        submitted_at: Duration::from_millis(10),
        started_at: Some(Duration::from_millis(12)),
        completed_at: Duration::from_millis(18),
        woken_at: Duration::from_millis(20),
        succeeded: true,
    }]);
    assert_eq!(ext_tl.elapsed, Duration::from_millis(20));
    assert_eq!(ext_tl.idle_time(), Duration::from_millis(10));
    let hist_sum: Duration = ext_tl
        .concurrency_histogram()
        .into_iter()
        .map(|(_, d)| d)
        .fold(Duration::ZERO, Duration::saturating_add);
    assert_eq!(hist_sum, ext_tl.elapsed);

    // 3. Inverted-only compute_spans on empty timeline renders "no spans recorded".
    let empty_svg = render_timeline_svg(
        &DagTimeline::default(),
        &SvgOptions::new().with_compute_spans(vec![ComputeSpan {
            job_id: None,
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: Some(0),
            start: Duration::from_millis(8),
            end: Duration::from_millis(3),
        }]),
    );
    assert!(empty_svg.contains("no spans recorded"));

    // 4. External-only RunReport (empty timings) preserves explicit workers in render_run_svg_with_workers.
    let mut b = DagBuilder::new();
    b.add("only", |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let runner = DagRunner::profiled(1).unwrap();
    let mut report = runner
        .run_compiled_with(
            &compiled,
            RunOptions {
                collect_timings: false,
                ..RunOptions::default()
            },
        )
        .unwrap();
    report.timings.clear();
    report.worker_spans.clear();
    report.external_spans.push(ExternalSpan {
        task: TaskId::new(0),
        class: DeviceClass::Gpu,
        submitted_at: Duration::ZERO,
        started_at: Some(Duration::from_millis(1)),
        completed_at: Duration::from_millis(2),
        woken_at: Duration::from_millis(3),
        succeeded: true,
    });
    let ext_only_svg =
        render_run_svg_with_workers(&report, &compiled, 4, Vec::new(), None).expect("svg");
    assert!(ext_only_svg.contains("4 DAG workers"));

    // 5. External-only DagTimeline::from_report preserves [0, report.elapsed) idle segment.
    report.elapsed = Duration::from_millis(10);
    let ext_only_tl = DagTimeline::from_report(&report).expect("timeline");
    assert_eq!(ext_only_tl.elapsed, Duration::from_millis(10));
    assert_eq!(ext_only_tl.idle_time(), Duration::from_millis(10));
    let ext_hist_sum: Duration = ext_only_tl
        .concurrency_histogram()
        .into_iter()
        .map(|(_, d)| d)
        .fold(Duration::ZERO, Duration::saturating_add);
    assert_eq!(ext_hist_sum, Duration::from_millis(10));

    // 6. Inverted-only WorkerSpan is ignored by with_worker_spans and SVG renders "no spans recorded".
    let inv_ws_tl = DagTimeline::default().with_worker_spans(&[WorkerSpan {
        worker: 5,
        phase: WorkerPhase::Task,
        start: Duration::from_millis(8),
        end: Duration::from_millis(2),
    }]);
    assert!(inv_ws_tl.worker_spans.is_empty());
    let inv_ws_svg = render_timeline_svg(&inv_ws_tl, &SvgOptions::new());
    assert!(inv_ws_svg.contains("no spans recorded"));
    assert!(inv_ws_svg.contains("1 DAG workers"));
    report.worker_spans.push(WorkerSpan {
        worker: 5,
        phase: WorkerPhase::Task,
        start: Duration::from_millis(8),
        end: Duration::from_millis(2),
    });
    let inv_from_run_svg = render_run_svg(&report, &compiled, Vec::new(), None).expect("svg");
    assert!(inv_from_run_svg.contains("1 DAG workers"));
}

#[test]
fn post_704_svg_handles_huge_parent_scheduler_spans_and_inverted_tagged_compute() {
    use shardag_viz::render_run_svg_with_workers;

    // 1. ComputeSpan with parent > u32::MAX must not panic in TaskId::new.
    let timings = vec![timing(TaskId::new(0), 0, 0, 5)];
    let tl = DagTimeline::from_timings(&timings, Duration::from_millis(5)).expect("tl");
    let huge_parent_svg = render_timeline_svg(
        &tl,
        &SvgOptions::new()
            .with_stats(
                DagParallelStats::from_timings(&timings, &[], Duration::from_millis(5), 1, 1)
                    .expect("stats"),
            )
            .with_compute_spans(vec![
                ComputeSpan {
                    job_id: Some(1),
                    parent: Some(usize::MAX),
                    lane: 0,
                    shard: 0,
                    worker: None,
                    start: Duration::ZERO,
                    end: Duration::from_millis(1),
                },
                ComputeSpan {
                    job_id: Some(1),
                    parent: Some(usize::MAX),
                    lane: 0,
                    shard: 1,
                    worker: None,
                    start: Duration::ZERO,
                    end: Duration::from_millis(4),
                },
            ]),
    );
    assert!(
        huge_parent_svg.contains(&format!("compute imbalance task#{}", usize::MAX)),
        "expected huge-parent fallback in header imbalance hint"
    );
    assert!(
        huge_parent_svg.contains(&format!("task#{} ", usize::MAX))
            || huge_parent_svg.contains(&format!("parent=task#{}", usize::MAX)),
        "expected huge-parent fallback in compute tooltip"
    );

    // 2. WorkerPhase::Scheduler-only spans render both Track 1 bar and "sched " total.
    let sched_tl = DagTimeline::default().with_worker_spans(&[WorkerSpan {
        worker: 0,
        phase: WorkerPhase::Scheduler,
        start: Duration::ZERO,
        end: Duration::from_millis(3),
    }]);
    let sched_svg = render_timeline_svg(&sched_tl, &SvgOptions::new());
    assert!(sched_svg.contains(r#"class="scheduler""#));
    assert!(sched_svg.contains("sched 3"));
    assert!(!sched_svg.contains("no spans recorded"));

    // 3. Inverted tagged ComputeSpan does not hide valid untagged ComputeSpan.
    let mut b = DagBuilder::new();
    b.add("t", |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let runner = DagRunner::profiled(1).unwrap();
    let report = runner
        .run_compiled_with(
            &compiled,
            RunOptions {
                collect_timings: true,
                ..RunOptions::default()
            },
        )
        .unwrap();
    let filtered_svg = render_run_svg_with_workers(
        &report,
        &compiled,
        1,
        vec![
            ComputeSpan {
                job_id: Some(999),
                parent: Some(0),
                lane: 0,
                shard: 0,
                worker: Some(0),
                start: Duration::from_millis(8),
                end: Duration::from_millis(2),
            },
            ComputeSpan {
                job_id: None,
                parent: Some(0),
                lane: 0,
                shard: 1,
                worker: Some(0),
                start: Duration::ZERO,
                end: Duration::from_millis(3),
            },
        ],
        None,
    )
    .expect("svg");
    assert!(filtered_svg.contains("1 compute shards"));
}
