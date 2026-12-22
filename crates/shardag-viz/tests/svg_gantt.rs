use std::time::Duration;

use shardag_exec::{ComputeSpan, ExternalSpan, TaskTiming};
use shardag_graph::{DagBuilder, DeviceClass, output};
use shardag_plan::CompiledDag;
use shardag_viz::{DagParallelStats, DagTimeline, SvgOptions, render_timeline_svg};

fn timing(id: usize, worker: usize, start_ms: u64, duration_ms: u64) -> TaskTiming {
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
    let timings = vec![timing(0, 0, 0, 10), timing(1, 1, 10, 8)];
    let mut timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(18)).expect("timeline");
    timeline.tasks[0].name = Some("physics_step".to_string());
    timeline.tasks[1].name = Some("render_prep".to_string());

    let options = SvgOptions::new()
        .with_title("CPU Frame")
        .with_critical_path(vec!["physics_step".to_string(), "render_prep".to_string()])
        .with_dependencies(vec![(0, 1)])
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
    let timings = vec![timing(0, 0, 0, 10), timing(1, 1, 2, 12)];
    let mut timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(20)).expect("timeline");
    timeline.tasks[0].name = Some("<tag>&\"name\"".to_string());
    timeline.tasks[1].name = Some("gpu_dispatch_日本語".to_string());

    let external_spans = vec![
        ExternalSpan {
            task: 1,
            class: DeviceClass::Gpu,
            submitted_at: Duration::from_millis(4),
            started_at: Some(Duration::from_millis(7)),
            completed_at: Duration::from_millis(16),
            woken_at: Duration::from_millis(18),
            succeeded: true,
        },
        ExternalSpan {
            task: 0,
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
            parent: Some(0),
            lane: 0,
            shard: 0,
            worker: None,
            start: Duration::from_millis(1),
            end: Duration::from_millis(5),
        },
        ComputeSpan {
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
        .with_dependencies(vec![(0, 1)])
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
    let timings = vec![timing(0, 0, 0, 5)];
    let spans = vec![
        ExternalSpan {
            task: 0,
            class: DeviceClass::Gpu,
            submitted_at: Duration::from_millis(2),
            started_at: Some(Duration::from_millis(5)), // queue = 3ms
            completed_at: Duration::from_millis(12),    // service = 7ms
            woken_at: Duration::from_millis(14),        // wake = 2ms, total = 12ms
            succeeded: true,
        },
        ExternalSpan {
            task: 1,
            class: DeviceClass::Gpu,
            submitted_at: Duration::from_millis(10),
            started_at: Some(Duration::from_millis(14)), // queue = 4ms
            completed_at: Duration::from_millis(19),     // service = 5ms
            woken_at: Duration::from_millis(25),         // wake = 6ms, total = 15ms
            succeeded: false,
        },
        ExternalSpan {
            task: 2,
            class: DeviceClass::DiskIo,
            submitted_at: Duration::from_millis(1),
            started_at: None,                        // queue = 0ms
            completed_at: Duration::from_millis(6),  // service = 5ms
            woken_at: Duration::from_millis(8),      // wake = 2ms, total = 7ms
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
    assert_eq!(opts.width, 1800.0);
}
