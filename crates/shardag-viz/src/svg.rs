//! 3-lane unified Gantt SVG renderer for DAG execution timelines.
//!
//! Renders up to three synchronized tracks on a shared time axis:
//! 1. **DAG CPU Workers** — task bars, worker scheduler phase spans,
//!    critical-path highlight, and optional dependency arrows.
//! 2. **Compute Shards** — `ComputeSpan` rows (caller `None` + physical
//!    compute workers `Some(w)`) when provided.
//! 3. **External Devices (Hetero)** — `ExternalSpan` rows grouped by
//!    [`DeviceClass`], separating `queue_wait`, `device_service` (red styling
//!    on failure), and `wake_delay`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::time::Duration;

use shardag_exec::{ComputeSpan, ExternalSpan, WorkerPhase};
use shardag_graph::DeviceClass;
use shardag_plan::CompiledDag;

use crate::parallel::{DagParallelStats, DagTimeline, external_span_durations};
use crate::svg_helpers::{
    LegendItem, SVG_DEFS, TIMELINE_STYLE_CSS, phase_color, short_label, svg_time, write_legend_row,
    xml_escape,
};

const EXTRA_DEVICE_CSS: &str = r#"<style>
.timeline .ext-lane{fill:var(--compute-lane);stroke:var(--compute-line)}
.timeline .ext-queue{fill:#dbeafe;fill-opacity:.55;stroke:#60a5fa;stroke-width:1;stroke-dasharray:2 1}
.timeline .ext-service-gpu{fill:#8b5cf6;fill-opacity:.88;stroke:#6d28d9;stroke-width:1}
.timeline .ext-service-disk{fill:#14b8a6;fill-opacity:.88;stroke:#0f766e;stroke-width:1}
.timeline .ext-service-net{fill:#f97316;fill-opacity:.88;stroke:#c2410c;stroke-width:1}
.timeline .ext-service-custom{fill:#ec4899;fill-opacity:.88;stroke:#be185d;stroke-width:1}
.timeline .ext-failed{fill:#fecaca;fill-opacity:.92;stroke:#dc2626;stroke-width:1.6}
.timeline .ext-wake{fill:#fde047;fill-opacity:.7;stroke:#ca8a04;stroke-width:.8}
.timeline .ext-failed-label{fill:#991b1b;font-size:9px;font-weight:600}
@media (prefers-color-scheme: dark){
  .timeline .ext-queue{fill:#1e3a5f;fill-opacity:.55;stroke:#60a5fa}
  .timeline .ext-failed{fill:#7f1d1d;fill-opacity:.9;stroke:#f87171}
  .timeline .ext-failed-label{fill:#fecaca}
}
</style>"#;

/// Options controlling [`render_timeline_svg`].
#[derive(Clone, Debug)]
pub struct SvgOptions {
    pub title: Option<String>,
    pub critical_path: Vec<String>,
    pub dependencies: Vec<(usize, usize)>,
    pub compute_spans: Vec<ComputeSpan>,
    pub all_dependencies: bool,
    pub width: f64,
}

impl Default for SvgOptions {
    fn default() -> Self {
        Self {
            title: None,
            critical_path: Vec::new(),
            dependencies: Vec::new(),
            compute_spans: Vec::new(),
            all_dependencies: false,
            width: 1800.0,
        }
    }
}

impl SvgOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    pub fn with_critical_path(mut self, critical_path: Vec<String>) -> Self {
        self.critical_path = critical_path;
        self
    }

    pub fn with_dependencies(mut self, dependencies: Vec<(usize, usize)>) -> Self {
        self.dependencies = dependencies;
        self
    }

    pub fn with_compute_spans(mut self, compute_spans: Vec<ComputeSpan>) -> Self {
        self.compute_spans = compute_spans;
        self
    }

    pub fn with_all_dependencies(mut self, all_dependencies: bool) -> Self {
        self.all_dependencies = all_dependencies;
        self
    }

    pub fn with_width(mut self, width: f64) -> Self {
        self.width = width;
        self
    }

    /// Populate dependency edges from a [`CompiledDag`].
    ///
    /// Critical-path task names are not retained in [`DagParallelStats`] and can
    /// be supplied via [`Self::with_critical_path`].
    pub fn from_dag(dag: &CompiledDag, stats: &DagParallelStats) -> Self {
        let _ = stats;
        let mut dependencies = Vec::new();
        for task in 0..dag.len() {
            for &dep in dag.dependencies(task) {
                dependencies.push((dep, task));
            }
        }
        Self {
            dependencies,
            ..Self::default()
        }
    }
}

fn device_class_label(class: DeviceClass) -> String {
    match class {
        DeviceClass::Gpu => "GPU".to_string(),
        DeviceClass::DiskIo => "DiskIo".to_string(),
        DeviceClass::NetIo => "NetIo".to_string(),
        DeviceClass::Custom(id) => format!("Custom({id})"),
    }
}

fn device_service_class(class: DeviceClass) -> &'static str {
    match class {
        DeviceClass::Gpu => "ext-service-gpu",
        DeviceClass::DiskIo => "ext-service-disk",
        DeviceClass::NetIo => "ext-service-net",
        DeviceClass::Custom(_) => "ext-service-custom",
    }
}

fn merge_intervals(mut intervals: Vec<(Duration, Duration)>) -> Vec<(Duration, Duration)> {
    intervals.sort_unstable_by_key(|&(start, end)| (start, end));
    let mut merged: Vec<(Duration, Duration)> = Vec::with_capacity(intervals.len());
    for (start, end) in intervals {
        if let Some((_, last_end)) = merged.last_mut()
            && start <= *last_end
        {
            *last_end = (*last_end).max(end);
            continue;
        }
        merged.push((start, end));
    }
    merged
}

/// Render a [`DagTimeline`] as a standalone 3-lane Gantt SVG document.
pub fn render_timeline_svg(timeline: &DagTimeline, options: &SvgOptions) -> String {
    const LEFT: f64 = 230.0;
    const RIGHT: f64 = 40.0;
    const TOP: f64 = 128.0;
    const LANE: f64 = 24.0;
    const BAR: f64 = 15.0;
    const SECTION_GAP: f64 = 38.0;

    let width = if options.width.is_finite() {
        options.width.max(LEFT + RIGHT + 120.0)
    } else {
        1800.0
    };
    let plot_width = width - LEFT - RIGHT;

    let max_elapsed = timeline
        .tasks
        .iter()
        .map(|task| task.end)
        .chain(timeline.worker_spans.iter().map(|span| span.end))
        .chain(options.compute_spans.iter().map(|span| span.end))
        .chain(timeline.external_spans.iter().flat_map(|span| {
            [
                span.submitted_at,
                span.started_at.unwrap_or(span.submitted_at),
                span.completed_at,
                span.woken_at,
            ]
        }))
        .fold(timeline.elapsed, Duration::max);
    let total_ns = max_elapsed.as_nanos().max(1) as f64;
    let x_at = |duration: Duration| {
        let ratio = (duration.as_nanos() as f64 / total_ns).clamp(0.0, 1.0);
        LEFT + ratio * plot_width
    };

    let workers = timeline
        .tasks
        .iter()
        .map(|task| task.worker)
        .chain(timeline.worker_spans.iter().map(|span| span.worker))
        .max()
        .unwrap_or(0)
        + 1;

    let compute_rows: Vec<Option<usize>> = if options.compute_spans.is_empty() {
        Vec::new()
    } else {
        let mut rows: Vec<Option<usize>> = options
            .compute_spans
            .iter()
            .map(|span| span.worker)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if !rows.contains(&None) {
            rows.insert(0, None);
        }
        rows
    };

    let mut external_by_class: BTreeMap<DeviceClass, Vec<&ExternalSpan>> = BTreeMap::new();
    for span in &timeline.external_spans {
        external_by_class.entry(span.class).or_default().push(span);
    }
    let external_classes: Vec<DeviceClass> = external_by_class.keys().copied().collect();

    let outer_bottom = TOP + workers as f64 * LANE;
    let compute_bottom = if compute_rows.is_empty() {
        outer_bottom
    } else {
        outer_bottom + SECTION_GAP + compute_rows.len() as f64 * LANE
    };
    let external_bottom = if external_classes.is_empty() {
        compute_bottom
    } else {
        compute_bottom + SECTION_GAP + external_classes.len() as f64 * LANE
    };

    let trace_stats = timeline.worker_trace_stats();
    let external_stats = timeline.external_trace_stats();
    let trace_section_height = if timeline.worker_spans.is_empty() {
        0.0
    } else {
        30.0 + trace_stats.per_worker.len() as f64 * 13.0
    };
    let external_summary_height = if external_stats.by_class.is_empty() {
        0.0
    } else {
        30.0 + external_stats.by_class.len() as f64 * 13.0
    };
    let height = external_bottom + 58.0 + external_summary_height + trace_section_height;

    let mut task_by_id = HashMap::new();
    for task in &timeline.tasks {
        task_by_id.insert(task.id, task);
    }
    let logical_task_count = timeline
        .tasks
        .iter()
        .map(|task| task.id)
        .collect::<BTreeSet<_>>()
        .len();
    let attempt_span_count = timeline.tasks.len();

    let mut compute_row = HashMap::new();
    for (index, worker) in compute_rows.iter().copied().enumerate() {
        compute_row.insert(worker, index);
    }

    let mut unaccounted_count = 0usize;
    let mut unaccounted_time = Duration::ZERO;
    let mut unaccounted_by_worker = vec![(0usize, Duration::ZERO); workers];
    for span in &timeline.worker_spans {
        if span.phase != WorkerPhase::Unaccounted || span.worker >= workers {
            continue;
        }
        unaccounted_count += 1;
        let duration = span.end.saturating_sub(span.start);
        unaccounted_time = unaccounted_time.saturating_add(duration);
        unaccounted_by_worker[span.worker].0 += 1;
        unaccounted_by_worker[span.worker].1 =
            unaccounted_by_worker[span.worker].1.saturating_add(duration);
    }

    let outer_busy: Vec<Vec<(Duration, Duration)>> = {
        let mut by_worker = vec![Vec::new(); workers];
        for task in &timeline.tasks {
            if task.worker < workers && task.end > task.start {
                by_worker[task.worker].push((task.start, task.end));
            }
        }
        by_worker.into_iter().map(merge_intervals).collect()
    };

    let compute_busy: HashMap<Option<usize>, Vec<(Duration, Duration)>> = {
        let mut by_worker: HashMap<Option<usize>, Vec<(Duration, Duration)>> = HashMap::new();
        for span in &options.compute_spans {
            if span.end > span.start {
                by_worker
                    .entry(span.worker)
                    .or_default()
                    .push((span.start, span.end));
            }
        }
        by_worker
            .into_iter()
            .map(|(worker, intervals)| (worker, merge_intervals(intervals)))
            .collect()
    };

    let compute_occupied: Vec<Vec<(Duration, Duration)>> = {
        let mut by_worker = vec![Vec::new(); workers];
        for span in &options.compute_spans {
            if span.end <= span.start {
                continue;
            }
            let worker = span.worker.or_else(|| {
                span.parent
                    .and_then(|id| task_by_id.get(&id))
                    .map(|task| task.worker)
            });
            if let Some(worker) = worker
                && worker < workers
            {
                by_worker[worker].push((span.start, span.end));
            }
        }
        by_worker.into_iter().map(merge_intervals).collect()
    };

    let dependency_edges: Vec<(usize, usize)> = if options.all_dependencies {
        options.dependencies.clone()
    } else {
        let mut latest: HashMap<usize, (usize, Duration)> = HashMap::new();
        for &(dependency, dependent) in &options.dependencies {
            let (Some(source), Some(target)) =
                (task_by_id.get(&dependency), task_by_id.get(&dependent))
            else {
                continue;
            };
            if target.start < source.end {
                continue;
            }
            match latest.get_mut(&dependent) {
                Some((_, end)) if *end >= source.end => {}
                Some((source_id, end)) => {
                    *source_id = dependency;
                    *end = source.end;
                }
                None => {
                    latest.insert(dependent, (dependency, source.end));
                }
            }
        }
        latest
            .into_iter()
            .map(|(dependent, (dependency, _))| (dependency, dependent))
            .collect()
    };

    let title = options
        .title
        .as_deref()
        .unwrap_or("DAG execution timeline — 3-lane gantt");

    let mut svg = String::new();
    writeln!(
        svg,
        r#"<svg class="timeline" xmlns="http://www.w3.org/2000/svg" width="{width:.0}" height="{height:.0}" viewBox="0 0 {width:.0} {height:.0}">"#
    )
    .expect("string write");
    svg.push_str(SVG_DEFS);
    svg.push_str(TIMELINE_STYLE_CSS);
    svg.push_str(EXTRA_DEVICE_CSS);

    writeln!(
        svg,
        r#"<rect x="0" y="0" width="{width:.0}" height="{height:.0}" class="bg"/>"#
    )
    .expect("string write");
    writeln!(
        svg,
        r#"<text x="{LEFT:.0}" y="26" class="title">{}</text>"#,
        xml_escape(title)
    )
    .expect("string write");
    writeln!(
        svg,
        r#"<text x="{LEFT:.0}" y="45" class="muted">elapsed {} · {} DAG workers · {} logical tasks / {} spans · {} compute shards · {} external spans · unaccounted {} spans / {} · {} dep edges</text>"#,
        svg_time(max_elapsed),
        workers,
        logical_task_count,
        attempt_span_count,
        options.compute_spans.len(),
        timeline.external_spans.len(),
        unaccounted_count,
        svg_time(unaccounted_time),
        dependency_edges.len(),
    )
    .expect("string write");

    // Legend panel reusing svg_helpers::write_legend_row + phase_color.
    writeln!(
        svg,
        r#"<rect x="{LEFT:.0}" y="54" width="{plot_width:.0}" height="52" rx="8" class="legend-panel"/>"#
    )
    .expect("string write");
    let worker_legend = [
        ("busy", "task"),
        ("critical", "critical"),
        ("borrowed", "compute"),
        ("caller", "caller"),
        ("parked", "parked"),
        ("skipped", "skip"),
        ("unaccounted", "unaccounted"),
        ("scheduledout", "offcpu"),
    ];
    let mut row1: Vec<LegendItem> = worker_legend
        .iter()
        .map(|&(key, label)| {
            let (fill, stroke) = phase_color(key);
            LegendItem {
                label,
                color: fill,
                stroke: Some(stroke),
            }
        })
        .collect();
    row1.push(LegendItem {
        label: "queue",
        color: "#dbeafe",
        stroke: Some("#60a5fa"),
    });
    row1.push(LegendItem {
        label: "failed",
        color: "#fecaca",
        stroke: Some("#dc2626"),
    });
    row1.push(LegendItem {
        label: "ext wake",
        color: "#fde047",
        stroke: Some("#ca8a04"),
    });
    write_legend_row(&mut svg, LEFT + 14.0, 72.0, plot_width - 28.0, &row1);

    let sched_legend = [
        ("readyscan", "scan"),
        ("skipcheck", "skip?"),
        ("claim", "claim"),
        ("dispatch", "dispatch"),
        ("lockwait", "lock"),
        ("jobhandoff", "handoff"),
        ("wake", "wake"),
        ("finalize", "finalize"),
        ("lease", "lease"),
        ("jobwait", "job wait"),
    ];
    let row2: Vec<LegendItem> = sched_legend
        .iter()
        .map(|&(key, label)| {
            let (fill, stroke) = phase_color(key);
            LegendItem {
                label,
                color: fill,
                stroke: Some(stroke),
            }
        })
        .collect();
    write_legend_row(&mut svg, LEFT + 14.0, 92.0, plot_width - 28.0, &row2);

    writeln!(
        svg,
        r#"<text x="{:.1}" y="92" class="legend-meta" text-anchor="end">time 0 … {}</text>"#,
        LEFT + plot_width - 14.0,
        svg_time(max_elapsed)
    )
    .expect("string write");

    // Time grid across all rendered tracks.
    for tick in 0..=10 {
        let x = LEFT + plot_width * tick as f64 / 10.0;
        writeln!(
            svg,
            r#"<line x1="{x:.1}" y1="{TOP:.0}" x2="{x:.1}" y2="{external_bottom:.1}" class="grid"/>"#
        )
        .expect("string write");
        writeln!(
            svg,
            r#"<text x="{x:.1}" y="{:.1}" class="muted" text-anchor="middle">{}</text>"#,
            external_bottom + 15.0,
            svg_time(max_elapsed.mul_f64(tick as f64 / 10.0))
        )
        .expect("string write");
    }

    // Track 1: DAG CPU Workers.
    writeln!(
        svg,
        r#"<text x="16" y="{:.1}" class="section">DAG CPU workers</text>"#,
        TOP - 12.0
    )
    .expect("string write");
    for worker in 0..workers {
        let y = TOP + worker as f64 * LANE;
        writeln!(
            svg,
            r#"<rect x="{LEFT:.0}" y="{y:.1}" width="{plot_width:.0}" height="{LANE:.0}" class="lane"/>"#
        )
        .expect("string write");
        writeln!(
            svg,
            r#"<text x="16" y="{:.1}">worker {worker}</text>"#,
            y + 16.0
        )
        .expect("string write");
        let (gaps, gap_time) = unaccounted_by_worker[worker];
        if gaps > 0 {
            writeln!(
                svg,
                r#"<text x="112" y="{:.1}" class="unaccounted-label">? {gaps} / {}</text>"#,
                y + 16.0,
                svg_time(gap_time)
            )
            .expect("string write");
        }
    }

    if timeline.tasks.is_empty()
        && timeline.worker_spans.is_empty()
        && options.compute_spans.is_empty()
        && timeline.external_spans.is_empty()
    {
        writeln!(
            svg,
            r#"<text x="{:.1}" y="{:.1}" class="muted">no spans recorded</text>"#,
            LEFT + 12.0,
            TOP + 16.0
        )
        .expect("string write");
    }

    // Worker scheduler phase background spans.
    for span in &timeline.worker_spans {
        let (class, label) = match span.phase {
            WorkerPhase::JobWait => ("jobwait", "jobwait"),
            WorkerPhase::Parked => ("parked", "parked"),
            WorkerPhase::Skip => ("skipped", "skip"),
            WorkerPhase::SkipCheck => ("skipcheck", "skip?"),
            WorkerPhase::ComputeProbe => ("computeprobe", "probe"),
            WorkerPhase::ScheduledOut => ("scheduledout", "offcpu"),
            WorkerPhase::Unaccounted => ("unaccounted", "?"),
            WorkerPhase::ReadyScan => ("readyscan", "scan"),
            WorkerPhase::Claim => ("claim", "claim"),
            WorkerPhase::Dispatch => ("dispatch", "dispatch"),
            WorkerPhase::Finalize => ("finalize", "finalize"),
            WorkerPhase::Lease => ("lease", "lease"),
            WorkerPhase::LockWait => ("lockwait", "lockwait"),
            WorkerPhase::JobHandoff => ("jobhandoff", "handoff"),
            WorkerPhase::Wake => ("wake", "wake"),
            WorkerPhase::Compute | WorkerPhase::Scheduler | WorkerPhase::Task => continue,
        };
        if span.worker >= workers || span.end <= span.start {
            continue;
        }
        if span.phase != WorkerPhase::Unaccounted
            && span.end.saturating_sub(span.start) < Duration::from_micros(10)
        {
            continue;
        }
        let y = TOP + span.worker as f64 * LANE + 1.0;
        let x1 = x_at(span.start).clamp(LEFT, LEFT + plot_width);
        let x2 = x_at(span.end).max(x1 + 1.0).min(LEFT + plot_width);
        let w = (x2 - x1).max(1.0);
        writeln!(
            svg,
            r#"<rect x="{x1:.1}" y="{y:.1}" width="{w:.1}" height="{:.0}" class="{class}"><title>worker {} {class}&#10;start={} end={} duration={}</title></rect>"#,
            LANE - 2.0,
            span.worker,
            svg_time(span.start),
            svg_time(span.end),
            svg_time(span.end.saturating_sub(span.start))
        )
        .expect("string write");
        if w > 28.0 {
            writeln!(
                svg,
                r#"<text x="{:.1}" y="{:.1}" class="phase-label">{label}</text>"#,
                x1 + 2.0,
                y + 10.0
            )
            .expect("string write");
        }
    }

    // Outer busy occupancy background.
    for (worker, intervals) in outer_busy.iter().enumerate() {
        let y = TOP + worker as f64 * LANE + 1.0;
        for &(start, end) in intervals {
            let x1 = x_at(start).clamp(LEFT, LEFT + plot_width);
            let x2 = x_at(end).max(x1 + 1.0).min(LEFT + plot_width);
            writeln!(
                svg,
                r#"<rect x="{x1:.1}" y="{y:.1}" width="{:.1}" height="{:.0}" class="busy"><title>worker {worker} busy&#10;start={} end={}</title></rect>"#,
                (x2 - x1).max(1.0),
                LANE - 2.0,
                svg_time(start),
                svg_time(end)
            )
            .expect("string write");
        }
    }

    // Borrowed compute intervals on DAG worker lanes.
    for (worker, intervals) in compute_occupied.iter().enumerate() {
        let y = TOP + worker as f64 * LANE + 1.0;
        for &(start, end) in intervals {
            let x1 = x_at(start).clamp(LEFT, LEFT + plot_width);
            let x2 = x_at(end).max(x1 + 1.0).min(LEFT + plot_width);
            writeln!(
                svg,
                r#"<rect x="{x1:.1}" y="{y:.1}" width="{:.1}" height="{:.0}" class="borrowed"><title>worker {worker} borrowed by compute&#10;start={} end={}</title></rect>"#,
                (x2 - x1).max(1.0),
                LANE - 2.0,
                svg_time(start),
                svg_time(end)
            )
            .expect("string write");
        }
    }

    for span in &timeline.worker_spans {
        if span.phase != WorkerPhase::Compute || span.worker >= workers || span.end <= span.start {
            continue;
        }
        let y = TOP + span.worker as f64 * LANE + 1.0;
        let x1 = x_at(span.start).clamp(LEFT, LEFT + plot_width);
        let x2 = x_at(span.end).max(x1 + 1.0).min(LEFT + plot_width);
        let w = (x2 - x1).max(1.0);
        writeln!(
            svg,
            r#"<rect x="{x1:.1}" y="{y:.1}" width="{w:.1}" height="{:.0}" class="borrowed"><title>worker {} compute&#10;start={} end={} duration={}</title></rect>"#,
            LANE - 2.0,
            span.worker,
            svg_time(span.start),
            svg_time(span.end),
            svg_time(span.end.saturating_sub(span.start))
        )
        .expect("string write");
        if w > 40.0 {
            writeln!(
                svg,
                r#"<text x="{:.1}" y="{:.1}" class="phase-label">compute</text>"#,
                x1 + 3.0,
                y + 11.0
            )
            .expect("string write");
        }
    }

    // Dependency arrows beneath task bars.
    for &(dependency, dependent) in &dependency_edges {
        let (Some(source), Some(target)) = (task_by_id.get(&dependency), task_by_id.get(&dependent))
        else {
            continue;
        };
        if source.worker >= workers || target.worker >= workers {
            continue;
        }
        let source_name = source.name.as_deref().unwrap_or("<unnamed>");
        let target_name = target.name.as_deref().unwrap_or("<unnamed>");
        let sx = x_at(source.end).min(LEFT + plot_width);
        let tx = x_at(target.start).clamp(LEFT, LEFT + plot_width);
        let sy = TOP + source.worker as f64 * LANE + LANE / 2.0;
        let ty = TOP + target.worker as f64 * LANE + LANE / 2.0;
        let dx = ((tx - sx).abs() * 0.45).max(24.0);
        let is_critical = options.critical_path.iter().any(|name| name == source_name)
            && options.critical_path.iter().any(|name| name == target_name);
        writeln!(
            svg,
            r#"<path d="M {sx:.1} {sy:.1} C {:.1} {sy:.1}, {:.1} {ty:.1}, {tx:.1} {ty:.1}" class="{}" marker-end="url(#dep-arrow{})"><title>{} → {}</title></path>"#,
            sx + dx,
            tx - dx,
            if is_critical { "dep-critical" } else { "dep" },
            if is_critical { "-critical" } else { "" },
            xml_escape(source_name),
            xml_escape(target_name),
        )
        .expect("string write");
    }

    // Task bars.
    for task in &timeline.tasks {
        let fallback_name = format!("task#{}", task.id);
        let name = task.name.as_deref().unwrap_or(&fallback_name);
        let y = TOP + task.worker as f64 * LANE + (LANE - BAR) / 2.0;
        let x1 = x_at(task.start).min(LEFT + plot_width);
        let x2 = x_at(task.end).max(x1 + 1.0).min(LEFT + plot_width);
        let bar_w = (x2 - x1).max(1.0);
        let is_critical = options.critical_path.iter().any(|critical| critical == name);
        writeln!(
            svg,
            r#"<rect x="{x1:.1}" y="{y:.1}" width="{bar_w:.1}" height="{BAR:.0}" rx="2" class="{}"><title>{}&#10;id={}&#10;worker {}&#10;attempt {}/{}&#10;start={} end={}&#10;duration={}</title></rect>"#,
            if is_critical { "critical" } else { "bar" },
            xml_escape(name),
            task.id,
            task.worker,
            task.attempt,
            task.attempts,
            svg_time(task.start),
            svg_time(task.end),
            svg_time(task.end.saturating_sub(task.start)),
        )
        .expect("string write");
        if bar_w > 42.0 {
            let max_chars = ((bar_w - 8.0) / 5.8).floor().clamp(1.0, 30.0) as usize;
            let base_label = short_label(name, max_chars);
            let label_name = if task.attempts > 1 {
                format!("{base_label} [try {}/{}]", task.attempt, task.attempts)
            } else {
                base_label
            };
            writeln!(
                svg,
                r#"<text x="{:.1}" y="{:.1}" class="bar-label">{}</text>"#,
                x1 + 4.0,
                y + 11.0,
                xml_escape(&label_name)
            )
            .expect("string write");
        }
    }

    // Track 2: Compute Shards.
    if !compute_rows.is_empty() {
        writeln!(
            svg,
            r#"<text x="16" y="{:.1}" class="section">Compute shards — caller + workers</text>"#,
            outer_bottom + 26.0
        )
        .expect("string write");
        for (index, worker) in compute_rows.iter().copied().enumerate() {
            let y = outer_bottom + SECTION_GAP + index as f64 * LANE;
            writeln!(
                svg,
                r#"<rect x="{LEFT:.0}" y="{y:.1}" width="{plot_width:.0}" height="{LANE:.0}" class="compute-lane"/>"#
            )
            .expect("string write");
            let label = worker
                .map(|worker| format!("worker-{worker}"))
                .unwrap_or_else(|| "caller".to_string());
            writeln!(
                svg,
                r#"<text x="16" y="{:.1}">{label}</text>"#,
                y + 16.0
            )
            .expect("string write");
            if let Some(intervals) = compute_busy.get(&worker) {
                let busy_class = if worker.is_none() { "caller" } else { "busy" };
                for &(start, end) in intervals {
                    let x1 = x_at(start).clamp(LEFT, LEFT + plot_width);
                    let x2 = x_at(end).max(x1 + 1.0).min(LEFT + plot_width);
                    writeln!(
                        svg,
                        r#"<rect x="{x1:.1}" y="{:.1}" width="{:.1}" height="{:.0}" class="{busy_class}"><title>{label} busy&#10;start={} end={}</title></rect>"#,
                        y + 1.0,
                        (x2 - x1).max(1.0),
                        LANE - 2.0,
                        svg_time(start),
                        svg_time(end)
                    )
                    .expect("string write");
                }
            }
        }
        for span in &options.compute_spans {
            let Some(row) = compute_row.get(&span.worker).copied() else {
                continue;
            };
            let y = outer_bottom + SECTION_GAP + row as f64 * LANE + (LANE - 11.0) / 2.0;
            let x1 = x_at(span.start).min(LEFT + plot_width);
            let x2 = x_at(span.end).max(x1 + 1.0).min(LEFT + plot_width);
            let bar_w = (x2 - x1).max(1.0);
            let parent = span
                .parent
                .and_then(|id| task_by_id.get(&id))
                .and_then(|task| task.name.as_deref())
                .unwrap_or("<unknown>");
            let worker_label = span
                .worker
                .map(|worker| format!("worker-{worker}"))
                .unwrap_or_else(|| "caller".to_string());
            let class = if span.worker.is_none() {
                "caller"
            } else {
                match span.lane {
                    0 => "compute-0",
                    1 => "compute-1",
                    _ => "caller",
                }
            };
            writeln!(
                svg,
                r#"<rect x="{x1:.1}" y="{y:.1}" width="{bar_w:.1}" height="11" rx="2" class="{class}"><title>{}&#10;{worker_label} · lane {} · shard {}&#10;start={} end={}&#10;duration={}</title></rect>"#,
                xml_escape(parent),
                span.lane,
                span.shard,
                svg_time(span.start),
                svg_time(span.end),
                svg_time(span.end.saturating_sub(span.start)),
            )
            .expect("string write");
            if bar_w > 60.0 {
                let max_chars = ((bar_w - 8.0) / 5.8).floor().clamp(1.0, 28.0) as usize;
                let label = xml_escape(&short_label(&format!("{parent}#{}", span.shard), max_chars));
                writeln!(
                    svg,
                    r#"<text x="{:.1}" y="{:.1}" class="bar-label">{label}</text>"#,
                    x1 + 4.0,
                    y + 9.0
                )
                .expect("string write");
            } else if span.worker.is_none() && bar_w > 36.0 {
                writeln!(
                    svg,
                    r#"<text x="{:.1}" y="{:.1}" class="bar-label">caller</text>"#,
                    x1 + 4.0,
                    y + 9.0
                )
                .expect("string write");
            }
        }
    }

    // Track 3: External Devices (Hetero).
    if !external_classes.is_empty() {
        writeln!(
            svg,
            r#"<text x="16" y="{:.1}" class="section">External devices (hetero)</text>"#,
            compute_bottom + 26.0
        )
        .expect("string write");
        for (index, &class) in external_classes.iter().enumerate() {
            let y = compute_bottom + SECTION_GAP + index as f64 * LANE;
            writeln!(
                svg,
                r#"<rect x="{LEFT:.0}" y="{y:.1}" width="{plot_width:.0}" height="{LANE:.0}" class="ext-lane"/>"#
            )
            .expect("string write");
            let class_label = device_class_label(class);
            writeln!(
                svg,
                r#"<text x="16" y="{:.1}">{}</text>"#,
                y + 16.0,
                xml_escape(&class_label)
            )
            .expect("string write");

            let Some(spans) = external_by_class.get(&class) else {
                continue;
            };
            let bar_y = y + (LANE - BAR) / 2.0;
            for span in spans {
                let (queue_wait, device_service, wake_delay, total) = external_span_durations(span);
                let task_label = task_by_id
                    .get(&span.task)
                    .and_then(|t| t.name.as_deref())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("task#{}", span.task));
                let status = if span.succeeded { "ok" } else { "failed" };

                // Queue wait segment (submitted_at -> started_at).
                if let Some(started) = span.started_at
                    && started > span.submitted_at
                {
                    let qx1 = x_at(span.submitted_at).clamp(LEFT, LEFT + plot_width);
                    let qx2 = x_at(started).max(qx1 + 1.0).min(LEFT + plot_width);
                    writeln!(
                        svg,
                        r#"<rect x="{qx1:.1}" y="{bar_y:.1}" width="{:.1}" height="{BAR:.0}" rx="2" class="ext-queue"><title>{} ({}) queue_wait&#10;submitted={} started={} wait={}</title></rect>"#,
                        (qx2 - qx1).max(1.0),
                        xml_escape(&task_label),
                        xml_escape(&class_label),
                        svg_time(span.submitted_at),
                        svg_time(started),
                        svg_time(queue_wait),
                    )
                    .expect("string write");
                }

                // Device service segment (started_at/submitted_at -> completed_at).
                let service_start = span.started_at.unwrap_or(span.submitted_at);
                let sx1 = x_at(service_start).clamp(LEFT, LEFT + plot_width);
                let sx2 = x_at(span.completed_at).max(sx1 + 1.0).min(LEFT + plot_width);
                let sw = (sx2 - sx1).max(1.0);
                let service_class = if span.succeeded {
                    device_service_class(class)
                } else {
                    "ext-failed"
                };
                writeln!(
                    svg,
                    r#"<rect x="{sx1:.1}" y="{bar_y:.1}" width="{sw:.1}" height="{BAR:.0}" rx="2" class="{service_class}"><title>{} ({}) [{status}]&#10;queue={} service={} wake={} total={}</title></rect>"#,
                    xml_escape(&task_label),
                    xml_escape(&class_label),
                    svg_time(queue_wait),
                    svg_time(device_service),
                    svg_time(wake_delay),
                    svg_time(total),
                )
                .expect("string write");
                if sw > 42.0 {
                    let max_chars = ((sw - 8.0) / 5.8).floor().clamp(1.0, 24.0) as usize;
                    let text_class = if span.succeeded {
                        "bar-label"
                    } else {
                        "ext-failed-label"
                    };
                    let inner = if span.succeeded {
                        short_label(&task_label, max_chars)
                    } else {
                        format!("! {}", short_label(&task_label, max_chars.saturating_sub(2)))
                    };
                    writeln!(
                        svg,
                        r#"<text x="{:.1}" y="{:.1}" class="{text_class}">{}</text>"#,
                        sx1 + 4.0,
                        bar_y + 11.0,
                        xml_escape(&inner)
                    )
                    .expect("string write");
                }

                // Wake delay segment (completed_at -> woken_at).
                if span.woken_at > span.completed_at {
                    let wx1 = x_at(span.completed_at).clamp(LEFT, LEFT + plot_width);
                    let wx2 = x_at(span.woken_at).max(wx1 + 1.0).min(LEFT + plot_width);
                    writeln!(
                        svg,
                        r#"<rect x="{wx1:.1}" y="{bar_y:.1}" width="{:.1}" height="{BAR:.0}" rx="1" class="ext-wake"><title>{} ({}) wake_delay&#10;completed={} woken={} delay={}</title></rect>"#,
                        (wx2 - wx1).max(1.0),
                        xml_escape(&task_label),
                        xml_escape(&class_label),
                        svg_time(span.completed_at),
                        svg_time(span.woken_at),
                        svg_time(wake_delay),
                    )
                    .expect("string write");
                }
            }
        }
    }

    let mut summary_cursor = external_bottom + 30.0;
    if !external_stats.by_class.is_empty() {
        writeln!(
            svg,
            r#"<text x="16" y="{summary_cursor:.1}" class="section">External device totals</text>"#
        )
        .expect("string write");
        for (index, stat) in external_stats.by_class.iter().enumerate() {
            let y = summary_cursor + 13.0 + index as f64 * 13.0;
            writeln!(
                svg,
                r#"<text x="16" y="{y:.1}" class="muted">{}  {} spans ({} ok / {} failed) · queue {} · service {} · wake {} · total {}</text>"#,
                xml_escape(&device_class_label(stat.class)),
                stat.count,
                stat.succeeded,
                stat.failed,
                svg_time(stat.queue_wait),
                svg_time(stat.device_service),
                svg_time(stat.wake_delay),
                svg_time(stat.total),
            )
            .expect("string write");
        }
        summary_cursor += external_summary_height;
    }

    if !timeline.worker_spans.is_empty() {
        writeln!(
            svg,
            r#"<text x="16" y="{summary_cursor:.1}" class="section">Worker phase totals</text>"#
        )
        .expect("string write");
        for (index, worker) in trace_stats.per_worker.iter().enumerate() {
            let y = summary_cursor + 13.0 + index as f64 * 13.0;
            writeln!(
                svg,
                r#"<text x="16" y="{y:.1}" class="muted">worker {}  scan {} · skip? {} · claim {} · dispatch {} · lock {} · handoff {} · wake {} · finalize {} · lease {} · parked {} · jobwait {} · compute {} · probe {} · offcpu {} · task {} · skip {} · unaccounted {} ({} spans, longest {})</text>"#,
                worker.worker,
                svg_time(worker.ready_scan),
                svg_time(worker.skip_check),
                svg_time(worker.claim),
                svg_time(worker.dispatch),
                svg_time(worker.lock_wait),
                svg_time(worker.job_handoff),
                svg_time(worker.wake),
                svg_time(worker.finalize),
                svg_time(worker.lease),
                svg_time(worker.parked),
                svg_time(worker.job_wait),
                svg_time(worker.compute),
                svg_time(worker.compute_probe),
                svg_time(worker.scheduled_out),
                svg_time(worker.task),
                svg_time(worker.skip),
                svg_time(worker.unaccounted),
                worker.unaccounted_spans,
                svg_time(worker.longest_unaccounted)
            )
            .expect("string write");
        }
    }

    writeln!(
        svg,
        r#"<text x="{LEFT:.0}" y="{:.1}" class="muted">gray arrows = start-gating · red arrows/bars = critical path · compute rows = caller + workers · external rows = queue / device service / wake delay</text>"#,
        height - 18.0
    )
    .expect("string write");
    svg.push_str("</svg>\n");
    svg
}
