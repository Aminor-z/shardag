//! 3-lane unified Gantt SVG renderer for DAG execution timelines.
//!
//! Renders up to three synchronized tracks on a shared time axis:
//! 1. **DAG CPU Workers** — task bars, worker scheduler phase spans,
//!    critical-path highlight, and optional dependency arrows.
//! 2. **Compute Shards** — `ComputeSpan` rows (caller `None` + physical
//!    compute workers `Some(w)`) with greedy sub-rows for concurrent overlaps.
//! 3. **External Devices (Hetero)** — `ExternalSpan` rows grouped by
//!    [`DeviceClass`], separating `queue_wait`, `device_service` (red styling
//!    on failure), and `wake_delay`, with greedy sub-rows for overlaps.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::fmt::Write as _;
use std::time::Duration;

use shardag_exec::{ComputeSpan, ExternalSpan, RunReport, WorkerPhase};
use shardag_graph::{DeviceClass, TaskId};
use shardag_plan::CompiledDag;

use crate::parallel::{
    DagParallelStats, DagTimeline, DagTimelineTask, ExternalClassStats, WorkerTraceStats,
    div_duration_u64, external_span_durations, mul_duration, normalize_external_span,
    summarize_compute_trace,
};
use crate::svg_helpers::{
    LegendItem, SVG_DEFS, TIMELINE_STYLE_CSS, nice_tick_step, phase_color, short_label, svg_time,
    write_legend_row, write_xml_escaped,
};

const EXTRA_DEVICE_CSS: &str = r#"<style>
.timeline .ext-lane{fill:var(--compute-lane);stroke:var(--compute-line)}
.timeline .ext-queue{fill:#dbeafe;fill-opacity:.55;stroke:#60a5fa;stroke-width:1;stroke-dasharray:2 1}
.timeline .ext-failed{fill:#fecaca;fill-opacity:.92;stroke:#dc2626;stroke-width:1.6}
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
    pub critical_path_ids: Vec<TaskId>,
    pub dependencies: Vec<(TaskId, TaskId)>,
    pub compute_spans: Vec<ComputeSpan>,
    pub stats: Option<DagParallelStats>,
    pub all_dependencies: bool,
    pub width: f64,
}

impl Default for SvgOptions {
    fn default() -> Self {
        Self {
            title: None,
            critical_path: Vec::new(),
            critical_path_ids: Vec::new(),
            dependencies: Vec::new(),
            compute_spans: Vec::new(),
            stats: None,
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

    pub fn with_critical_path_ids(mut self, ids: Vec<TaskId>) -> Self {
        self.critical_path_ids = ids;
        self
    }

    pub fn with_dependencies(mut self, dependencies: Vec<(TaskId, TaskId)>) -> Self {
        self.dependencies = dependencies;
        self
    }

    pub fn with_compute_spans(mut self, compute_spans: Vec<ComputeSpan>) -> Self {
        self.compute_spans = compute_spans;
        self
    }

    pub fn with_stats(mut self, stats: DagParallelStats) -> Self {
        self.stats = Some(stats);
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

    /// Populate dependency edges and parallel stats from a [`CompiledDag`] and
    /// [`DagParallelStats`].
    pub fn from_dag(dag: &CompiledDag, stats: &DagParallelStats) -> Self {
        let mut dependencies = Vec::new();
        for task in 0..dag.len() {
            let task = TaskId::new(task);
            for &dep in dag.dependencies(task) {
                dependencies.push((dep, task));
            }
        }
        Self {
            dependencies,
            stats: Some(stats.clone()),
            ..Self::default()
        }
    }

    /// Derive dependencies, parallel stats, and critical-path IDs/names from a
    /// [`CompiledDag`] and [`RunReport`], inferring `workers` as
    /// `max_observed_worker + 1`.
    ///
    /// Prefer [`Self::from_run_with_workers`] when the pool size is known so
    /// idle workers are included in utilization metrics.
    pub fn from_run(dag: &CompiledDag, report: &RunReport) -> Self {
        let workers = report
            .timings
            .iter()
            .map(|timing| timing.worker)
            .chain(
                report
                    .worker_spans
                    .iter()
                    .filter(|span| span.end > span.start)
                    .map(|span| span.worker),
            )
            .max()
            .map(|w| w.saturating_add(1))
            .unwrap_or(1);
        Self::from_run_with_workers(dag, report, workers)
    }

    /// Derive dependencies, parallel stats, and critical-path IDs/names using
    /// an explicit worker pool size.
    pub fn from_run_with_workers(dag: &CompiledDag, report: &RunReport, workers: usize) -> Self {
        let mut dependencies = Vec::new();
        for task in 0..dag.len() {
            let task = TaskId::new(task);
            for &dep in dag.dependencies(task) {
                dependencies.push((dep, task));
            }
        }
        let critical_path_ids = report.critical_path.clone();
        let critical_path = critical_path_ids
            .iter()
            .map(|&id| {
                if id.index() < dag.len() {
                    let name = dag.name(id);
                    if !name.is_empty() {
                        name.to_string()
                    } else {
                        dag.task_key(id).to_string()
                    }
                } else {
                    format!("task#{id}")
                }
            })
            .collect();
        let stats = DagParallelStats::from_report(report, workers.max(1));
        Self {
            critical_path,
            critical_path_ids,
            dependencies,
            stats,
            ..Self::default()
        }
    }
}

/// One-call convenience wrapper to render a [`RunReport`] against its
/// [`CompiledDag`] as a standalone 3-lane Gantt SVG.
///
/// Returns `None` when the report has no timings, worker spans, or external spans.
///
/// Prefer [`render_run_svg_with_workers`] when the worker pool size is known so
/// idle workers are included in lanes and utilization metrics.
pub fn render_run_svg(
    report: &RunReport,
    dag: &CompiledDag,
    compute_spans: Vec<ComputeSpan>,
    title: Option<&str>,
) -> Option<String> {
    let workers = report
        .timings
        .iter()
        .map(|timing| timing.worker)
        .chain(
            report
                .worker_spans
                .iter()
                .filter(|span| span.end > span.start)
                .map(|span| span.worker),
        )
        .max()
        .map(|w| w.saturating_add(1))
        .unwrap_or(1);
    render_run_svg_with_workers(report, dag, workers, compute_spans, title)
}

#[inline]
fn parent_task_id(parent: usize) -> Option<TaskId> {
    u32::try_from(parent).ok().map(TaskId::from_u32)
}

/// Like [`render_run_svg`], using an explicit worker pool size so idle workers
/// are included in utilization metrics.
pub fn render_run_svg_with_workers(
    report: &RunReport,
    dag: &CompiledDag,
    workers: usize,
    compute_spans: Vec<ComputeSpan>,
    title: Option<&str>,
) -> Option<String> {
    let timeline = DagTimeline::from_report_for_dag(report, dag)?;
    let job_id = report.job_id();
    let has_tagged = compute_spans
        .iter()
        .any(|span| span.end > span.start && span.job_id.is_some());
    let filtered_compute: Vec<ComputeSpan> = compute_spans
        .into_iter()
        .filter(|span| span.end > span.start && (!has_tagged || span.job_id == Some(job_id)))
        .collect();
    let mut options = SvgOptions::from_run_with_workers(dag, report, workers)
        .with_compute_spans(filtered_compute);
    if let Some(title) = title {
        options = options.with_title(title);
    }
    Some(render_timeline_svg_with_min_workers(
        &timeline,
        &options,
        workers.max(1),
    ))
}

fn task_display_name(task: &DagTimelineTask) -> Cow<'_, str> {
    match task.name.as_deref() {
        Some(name) => Cow::Borrowed(name),
        None => Cow::Owned(format!("task#{}", task.id)),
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

/// Greedily pack potentially overlapping half-open intervals into sub-rows.
///
/// Returns `(subrow_for_original_index, subrow_count)`.
fn assign_subrows<T>(
    items: &[T],
    range: impl Fn(&T) -> (Duration, Duration),
) -> (Vec<usize>, usize) {
    if items.is_empty() {
        return (Vec::new(), 1);
    }
    let mut order: Vec<(Duration, Duration, usize)> = items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let (start, end) = range(item);
            (start, end.max(start), index)
        })
        .collect();
    order.sort_unstable_by_key(|&(start, end, index)| (start, end, index));

    let mut heap: BinaryHeap<Reverse<(Duration, usize)>> = BinaryHeap::new();
    let mut row_count = 0usize;
    let mut assigned = vec![0usize; items.len()];
    for (start, end, index) in order {
        let row = if let Some(&Reverse((earliest_end, r))) = heap.peek()
            && earliest_end <= start
        {
            heap.pop();
            r
        } else {
            let r = row_count;
            row_count += 1;
            r
        };
        heap.push(Reverse((end, row)));
        assigned[index] = row;
    }
    (assigned, row_count.max(1))
}

/// Wrap `prefix` + `entries` (separated by `" · "`) into lines of at most `max_chars`.
fn wrap_phase_entries(prefix: &str, entries: &[String], max_chars: usize) -> Vec<String> {
    if entries.is_empty() {
        return vec![format!("{prefix}  (none)")];
    }
    let limit = max_chars.max(40);
    let prefix_chars = prefix.chars().count();
    let cont_chars = prefix_chars.min(10) + 2;
    let cont_prefix = " ".repeat(cont_chars);
    let mut lines: Vec<String> = Vec::new();
    let mut current = format!("{prefix}  ");
    let mut current_chars = prefix_chars + 2;
    let mut first_on_line = true;
    for entry in entries {
        let sep_len = if first_on_line { 0 } else { 3 };
        let entry_chars = entry.chars().count();
        if !first_on_line && current_chars + sep_len + entry_chars > limit {
            lines.push(current);
            current = format!("{cont_prefix}{entry}");
            current_chars = cont_chars + entry_chars;
        } else {
            if !first_on_line {
                current.push_str(" · ");
                current_chars += 3;
            }
            current.push_str(entry);
            current_chars += entry_chars;
            first_on_line = false;
        }
    }
    lines.push(current);
    lines
}

fn format_pct(value: Duration, total: Duration) -> f64 {
    if total.is_zero() {
        0.0
    } else {
        (value.as_secs_f64() / total.as_secs_f64()) * 100.0
    }
}

/// Render a [`DagTimeline`] as a standalone 3-lane Gantt SVG document.
pub fn render_timeline_svg(timeline: &DagTimeline, options: &SvgOptions) -> String {
    render_timeline_svg_with_min_workers(timeline, options, 1)
}

fn render_timeline_svg_with_min_workers(
    timeline: &DagTimeline,
    options: &SvgOptions,
    min_workers: usize,
) -> String {
    const LEFT: f64 = 230.0;
    const RIGHT: f64 = 40.0;
    const LANE: f64 = 24.0;
    const BAR: f64 = 15.0;
    const COMPUTE_BAR_H: f64 = 11.0;
    const COMPUTE_SUB_STEP: f64 = 15.0;
    const EXT_SUB_STEP: f64 = 19.0;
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
        .filter(|task| task.end > task.start)
        .map(|task| task.end)
        .chain(
            timeline
                .worker_spans
                .iter()
                .filter(|span| span.end > span.start)
                .map(|span| span.end),
        )
        .chain(
            options
                .compute_spans
                .iter()
                .filter(|span| span.end > span.start)
                .map(|span| span.end),
        )
        .chain(timeline.external_spans.iter().map(|span| {
            let (_, _, _, woken) = normalize_external_span(span);
            woken
        }))
        .fold(timeline.elapsed, Duration::max);
    let total_ns = max_elapsed.as_nanos().max(1) as f64;
    let x_at = |duration: Duration| {
        let ratio = (duration.as_nanos() as f64 / total_ns).clamp(0.0, 1.0);
        LEFT + ratio * plot_width
    };

    let has_valid_worker_spans = timeline
        .worker_spans
        .iter()
        .any(|span| span.end > span.start);
    let workers = timeline
        .tasks
        .iter()
        .map(|task| task.worker)
        .chain(
            timeline
                .worker_spans
                .iter()
                .filter(|span| span.end > span.start)
                .map(|span| span.worker),
        )
        .max()
        .map(|w| w.saturating_add(1))
        .unwrap_or(1)
        .max(min_workers)
        .max(options.stats.as_ref().map_or(1, |s| s.workers));

    let mut compute_spans_by_row: HashMap<Option<usize>, Vec<&ComputeSpan>> = HashMap::new();
    let mut valid_compute_spans = 0usize;
    for span in &options.compute_spans {
        if span.end > span.start {
            compute_spans_by_row
                .entry(span.worker)
                .or_default()
                .push(span);
            valid_compute_spans += 1;
        }
    }
    let compute_rows: Vec<Option<usize>> = if compute_spans_by_row.is_empty() {
        Vec::new()
    } else {
        let mut rows: Vec<Option<usize>> = compute_spans_by_row
            .keys()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if !rows.contains(&None) {
            rows.insert(0, None);
        }
        rows
    };

    let mut compute_layouts: Vec<(Vec<usize>, usize, f64)> = Vec::with_capacity(compute_rows.len());
    for worker in &compute_rows {
        let spans = compute_spans_by_row
            .get(worker)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let (subrows, count) = assign_subrows(spans, |span| (span.start, span.end));
        let row_h = if count <= 1 {
            LANE
        } else {
            6.0 + count as f64 * COMPUTE_SUB_STEP
        };
        compute_layouts.push((subrows, count, row_h));
    }

    type ExternalClassBucket<'a> = (
        Vec<&'a ExternalSpan>,
        Vec<(Duration, Duration, Duration, Duration)>,
        Duration,
        ExternalClassStats,
    );
    let mut external_by_class: BTreeMap<DeviceClass, ExternalClassBucket<'_>> = BTreeMap::new();
    for span in &timeline.external_spans {
        let durs = external_span_durations(span);
        let entry = external_by_class.entry(span.class).or_insert_with(|| {
            (
                Vec::new(),
                Vec::new(),
                Duration::ZERO,
                ExternalClassStats {
                    class: span.class,
                    count: 0,
                    succeeded: 0,
                    failed: 0,
                    queue_wait: Duration::ZERO,
                    device_service: Duration::ZERO,
                    wake_delay: Duration::ZERO,
                    total: Duration::ZERO,
                },
            )
        });
        entry.0.push(span);
        entry.1.push(durs);
        entry.2 = entry.2.max(durs.3);

        let stat = &mut entry.3;
        stat.count += 1;
        if span.succeeded {
            stat.succeeded += 1;
        } else {
            stat.failed += 1;
        }
        stat.queue_wait = stat.queue_wait.saturating_add(durs.0);
        stat.device_service = stat.device_service.saturating_add(durs.1);
        stat.wake_delay = stat.wake_delay.saturating_add(durs.2);
        stat.total = stat.total.saturating_add(durs.3);
    }
    let external_classes: Vec<DeviceClass> = external_by_class.keys().copied().collect();

    let mut ext_layouts: Vec<(Vec<usize>, usize, f64)> = Vec::with_capacity(external_classes.len());
    for class in &external_classes {
        let spans = external_by_class
            .get(class)
            .map(|(spans, _, _, _)| spans.as_slice())
            .unwrap_or(&[]);
        let (subrows, count) = assign_subrows(spans, |span| {
            let (submitted, _, _, woken) = normalize_external_span(span);
            (submitted, woken)
        });
        let row_h = if count <= 1 {
            LANE
        } else {
            6.0 + count as f64 * EXT_SUB_STEP
        };
        ext_layouts.push((subrows, count, row_h));
    }

    // Build dynamic legend panel before computing TOP so wrapped rows never overlap.
    let legend_panel_y = if options.stats.is_some() { 72.0 } else { 54.0 };
    let mut legend_buf = String::new();
    let row1_items: Vec<LegendItem> = [
        ("bar", "task", "bar"),
        ("busy", "busy", "busy"),
        ("critical", "critical", "critical"),
        ("borrowed", "compute", "borrowed"),
        ("compute-0", "compute-0", "compute-0"),
        ("compute-1", "compute-1", "compute-1"),
        ("caller", "caller", "caller"),
        ("parked", "parked", "parked"),
        ("skipped", "skip", "skipped"),
        ("unaccounted", "unaccounted", "unaccounted"),
        ("scheduledout", "offcpu", "scheduledout"),
    ]
    .iter()
    .map(|&(key, label, class)| {
        let (fill, stroke) = phase_color(key);
        LegendItem {
            label,
            color: fill,
            stroke: Some(stroke),
            class: Some(class),
        }
    })
    .chain([
        LegendItem {
            label: "GPU",
            color: "#7c3aed",
            stroke: Some("#5b21b6"),
            class: Some("ext-service-gpu"),
        },
        LegendItem {
            label: "DiskIo",
            color: "#0f766e",
            stroke: Some("#115e59"),
            class: Some("ext-service-disk"),
        },
        LegendItem {
            label: "NetIo",
            color: "#c2410c",
            stroke: Some("#9a3412"),
            class: Some("ext-service-net"),
        },
        LegendItem {
            label: "Custom",
            color: "#be185d",
            stroke: Some("#9d174d"),
            class: Some("ext-service-custom"),
        },
        LegendItem {
            label: "queue",
            color: "#dbeafe",
            stroke: Some("#60a5fa"),
            class: Some("ext-queue"),
        },
        LegendItem {
            label: "failed",
            color: "#fecaca",
            stroke: Some("#dc2626"),
            class: Some("ext-failed"),
        },
        LegendItem {
            label: "ext wake",
            color: "#fde047",
            stroke: Some("#ca8a04"),
            class: Some("ext-wake"),
        },
    ])
    .collect();

    let row2_items: Vec<LegendItem> = [
        ("readyscan", "scan", "readyscan"),
        ("skipcheck", "skip?", "skipcheck"),
        ("computeprobe", "probe", "computeprobe"),
        ("scheduler", "sched", "scheduler"),
        ("claim", "claim", "claim"),
        ("dispatch", "dispatch", "dispatch"),
        ("lockwait", "lock", "lockwait"),
        ("jobhandoff", "handoff", "jobhandoff"),
        ("wake", "wake", "wake"),
        ("finalize", "finalize", "finalize"),
        ("lease", "lease", "lease"),
        ("jobwait", "job wait", "jobwait"),
    ]
    .iter()
    .map(|&(key, label, class)| {
        let (fill, stroke) = phase_color(key);
        LegendItem {
            label,
            color: fill,
            stroke: Some(stroke),
            class: Some(class),
        }
    })
    .collect();

    let row1_bottom = write_legend_row(
        &mut legend_buf,
        LEFT + 14.0,
        legend_panel_y + 18.0,
        plot_width - 28.0,
        &row1_items,
    );
    let row2_bottom = write_legend_row(
        &mut legend_buf,
        LEFT + 14.0,
        row1_bottom + 14.0,
        plot_width - 28.0,
        &row2_items,
    );
    let legend_panel_h = (row2_bottom + 7.0) - legend_panel_y;
    let top = legend_panel_y + legend_panel_h + 28.0;

    let outer_bottom = top + workers as f64 * LANE;
    let mut compute_row_y = Vec::with_capacity(compute_rows.len());
    let compute_bottom = if compute_rows.is_empty() {
        outer_bottom
    } else {
        let mut cursor = outer_bottom + SECTION_GAP;
        for &(_, _, row_h) in &compute_layouts {
            compute_row_y.push(cursor);
            cursor += row_h;
        }
        cursor
    };

    let mut ext_row_y = Vec::with_capacity(external_classes.len());
    let external_bottom = if external_classes.is_empty() {
        compute_bottom
    } else {
        let mut cursor = compute_bottom + SECTION_GAP;
        for &(_, _, row_h) in &ext_layouts {
            ext_row_y.push(cursor);
            cursor += row_h;
        }
        cursor
    };

    let trace_stats = if has_valid_worker_spans {
        timeline.worker_trace_stats()
    } else {
        WorkerTraceStats::default()
    };

    // Pre-wrap Worker phase totals so height is exact and nothing overflows horizontally.
    let max_summary_chars = ((width - 32.0) / 6.2).floor().max(40.0) as usize;
    let mut wrapped_worker_lines: Vec<String> = Vec::new();
    if has_valid_worker_spans {
        for worker in &trace_stats.per_worker {
            let mut entries = Vec::new();
            let phases = [
                ("scan", worker.ready_scan),
                ("skip?", worker.skip_check),
                ("claim", worker.claim),
                ("dispatch", worker.dispatch),
                ("lock", worker.lock_wait),
                ("handoff", worker.job_handoff),
                ("wake", worker.wake),
                ("finalize", worker.finalize),
                ("lease", worker.lease),
                ("parked", worker.parked),
                ("jobwait", worker.job_wait),
                ("compute", worker.compute),
                ("probe", worker.compute_probe),
                ("sched", worker.scheduler),
                ("offcpu", worker.scheduled_out),
                ("task", worker.task),
                ("skip", worker.skip),
            ];
            for (label, dur) in phases {
                if !dur.is_zero() {
                    entries.push(format!("{label} {}", svg_time(dur)));
                }
            }
            if worker.unaccounted_spans > 0 || !worker.unaccounted.is_zero() {
                entries.push(format!(
                    "unaccounted {} ({} spans, longest {})",
                    svg_time(worker.unaccounted),
                    worker.unaccounted_spans,
                    svg_time(worker.longest_unaccounted)
                ));
            }
            let prefix = format!("worker {}", worker.worker);
            wrapped_worker_lines.extend(wrap_phase_entries(&prefix, &entries, max_summary_chars));
        }
    }

    let mut wrapped_external_lines: Vec<String> = Vec::new();
    for (_, _, max_total, stat) in external_by_class.values() {
        let avg_total = if stat.count == 0 {
            Duration::ZERO
        } else {
            div_duration_u64(stat.total, stat.count as u64)
        };
        let pct_elapsed = format_pct(stat.total, max_elapsed);
        let prefix = device_class_label(stat.class);
        let entries = vec![
            format!(
                "{} spans ({} ok / {} failed)",
                stat.count, stat.succeeded, stat.failed
            ),
            format!("queue {}", svg_time(stat.queue_wait)),
            format!("service {}", svg_time(stat.device_service)),
            format!("wake {}", svg_time(stat.wake_delay)),
            format!(
                "sum {} (avg {}, max {}, {pct_elapsed:.1}% elapsed)",
                svg_time(stat.total),
                svg_time(avg_total),
                svg_time(*max_total)
            ),
        ];
        wrapped_external_lines.extend(wrap_phase_entries(&prefix, &entries, max_summary_chars));
    }

    let trace_section_height = if wrapped_worker_lines.is_empty() {
        0.0
    } else {
        26.0 + wrapped_worker_lines.len() as f64 * 13.0
    };
    let external_summary_height = if wrapped_external_lines.is_empty() {
        0.0
    } else {
        26.0 + wrapped_external_lines.len() as f64 * 13.0
    };
    let height = external_bottom + 58.0 + external_summary_height + trace_section_height;

    // Multi-attempt task lookup: (first_attempt, last_attempt) per TaskId.
    let mut task_attempts: HashMap<TaskId, (&DagTimelineTask, &DagTimelineTask)> = HashMap::new();
    let mut tasks_by_id: HashMap<TaskId, Vec<&DagTimelineTask>> = HashMap::new();
    for task in &timeline.tasks {
        if valid_compute_spans > 0 {
            tasks_by_id.entry(task.id).or_default().push(task);
        }
        task_attempts
            .entry(task.id)
            .and_modify(|(first, last)| {
                if task.start < first.start {
                    *first = task;
                }
                if task.end >= last.end {
                    *last = task;
                }
            })
            .or_insert((task, task));
    }
    let logical_task_count = task_attempts.len();
    let attempt_span_count = timeline.tasks.len();

    for attempts in tasks_by_id.values_mut() {
        if attempts.len() > 1 {
            attempts.sort_unstable_by_key(|t| (t.start, t.end));
        }
    }
    let resolve_parent_task =
        |parent_id: TaskId, span_start: Duration| -> Option<&DagTimelineTask> {
            let attempts = tasks_by_id.get(&parent_id)?;
            let idx = attempts.partition_point(|t| t.start <= span_start);
            for prev in (0..idx).rev() {
                let candidate = attempts[prev];
                if candidate.start <= span_start && span_start <= candidate.end {
                    return Some(candidate);
                }
            }
            attempts.get(idx.saturating_sub(1)).copied()
        };

    // Critical-path matching using consecutive pairs so shortcut edges are not falsely highlighted.
    let use_critical_ids = !options.critical_path_ids.is_empty();
    let critical_id_set: HashSet<TaskId> = options.critical_path_ids.iter().copied().collect();
    let critical_edge_ids: HashSet<(TaskId, TaskId)> = options
        .critical_path_ids
        .windows(2)
        .map(|w| (w[0], w[1]))
        .collect();
    let (critical_name_set, critical_edge_names): (HashSet<&str>, HashSet<(&str, &str)>) =
        if use_critical_ids {
            (HashSet::new(), HashSet::new())
        } else {
            (
                options.critical_path.iter().map(String::as_str).collect(),
                options
                    .critical_path
                    .windows(2)
                    .map(|w| (w[0].as_str(), w[1].as_str()))
                    .collect(),
            )
        };

    let unaccounted_count = trace_stats.unaccounted_spans;
    let unaccounted_time = trace_stats.unaccounted;
    let unaccounted_by_worker: Vec<(usize, Duration)> = (0..workers)
        .map(|w| {
            trace_stats
                .per_worker
                .get(w)
                .map_or((0, Duration::ZERO), |stat| {
                    (stat.unaccounted_spans, stat.unaccounted)
                })
        })
        .collect();

    let outer_busy: Vec<Vec<(Duration, Duration)>> = {
        let mut by_worker = vec![Vec::new(); workers];
        for task in &timeline.tasks {
            if task.worker < workers && task.end > task.start {
                by_worker[task.worker].push((task.start, task.end));
            }
        }
        by_worker.into_iter().map(merge_intervals).collect()
    };

    let compute_busy: HashMap<Option<usize>, Vec<(Duration, Duration)>> = compute_spans_by_row
        .iter()
        .map(|(&worker, spans)| {
            let intervals: Vec<(Duration, Duration)> = spans
                .iter()
                .filter(|span| span.end > span.start)
                .map(|span| (span.start, span.end))
                .collect();
            (worker, merge_intervals(intervals))
        })
        .collect();

    let explicit_compute_by_worker: Vec<Vec<(Duration, Duration)>> = if valid_compute_spans > 0 {
        let mut by_worker = vec![Vec::new(); workers];
        for span in &timeline.worker_spans {
            if span.phase == WorkerPhase::Compute && span.worker < workers && span.end > span.start
            {
                by_worker[span.worker].push((span.start, span.end));
            }
        }
        by_worker.into_iter().map(merge_intervals).collect()
    } else {
        Vec::new()
    };

    let compute_occupied: Vec<Vec<(Duration, Duration)>> = if valid_compute_spans > 0 {
        let mut by_worker = vec![Vec::new(); workers];
        for span in &options.compute_spans {
            if span.end <= span.start {
                continue;
            }
            let worker = span.worker.or_else(|| {
                span.parent
                    .and_then(parent_task_id)
                    .and_then(|id| resolve_parent_task(id, span.start))
                    .map(|task| task.worker)
            });
            let Some(worker) = worker else {
                continue;
            };
            if worker >= workers {
                continue;
            }
            let excluded = &explicit_compute_by_worker[worker];
            let mut cursor = span.start;
            let mut idx = excluded.partition_point(|&(_, iv_end)| iv_end <= cursor);
            while idx < excluded.len() && excluded[idx].0 < span.end {
                let (iv_start, iv_end) = excluded[idx];
                if iv_start > cursor {
                    by_worker[worker].push((cursor, iv_start));
                }
                cursor = cursor.max(iv_end);
                if cursor >= span.end {
                    break;
                }
                idx += 1;
            }
            if cursor < span.end {
                by_worker[worker].push((cursor, span.end));
            }
        }
        by_worker.into_iter().map(merge_intervals).collect()
    } else {
        Vec::new()
    };

    let dependency_edges: Cow<'_, [(TaskId, TaskId)]> = if options.all_dependencies {
        Cow::Owned(
            options
                .dependencies
                .iter()
                .copied()
                .filter(|&(dependency, dependent)| {
                    matches!(
                        (task_attempts.get(&dependency), task_attempts.get(&dependent)),
                        (Some((_, source)), Some((target, _)))
                            if source.worker < workers && target.worker < workers
                    )
                })
                .collect(),
        )
    } else {
        let mut latest: BTreeMap<TaskId, (TaskId, Duration)> = BTreeMap::new();
        let mut kept: Vec<(TaskId, TaskId)> = Vec::new();
        let mut seen: HashSet<(TaskId, TaskId)> = HashSet::new();
        for &(dependency, dependent) in &options.dependencies {
            let (Some((_, source)), Some((target, _))) = (
                task_attempts.get(&dependency),
                task_attempts.get(&dependent),
            ) else {
                continue;
            };
            let is_critical = if use_critical_ids {
                critical_edge_ids.contains(&(dependency, dependent))
            } else {
                let source_name = task_display_name(source);
                let target_name = task_display_name(target);
                critical_edge_names.contains(&(source_name.as_ref(), target_name.as_ref()))
            };
            // Always retain critical-path edges (even on overlap or when another dep ended later).
            if is_critical && seen.insert((dependency, dependent)) {
                kept.push((dependency, dependent));
            }
            if target.start < source.end {
                continue;
            }
            match latest.get_mut(&dependent) {
                Some((source_id, end))
                    if *end > source.end || (*end == source.end && *source_id <= dependency) => {}
                Some((source_id, end)) => {
                    *source_id = dependency;
                    *end = source.end;
                }
                None => {
                    latest.insert(dependent, (dependency, source.end));
                }
            }
        }
        for (dependent, (dependency, _)) in latest {
            if seen.insert((dependency, dependent)) {
                kept.push((dependency, dependent));
            }
        }
        Cow::Owned(kept)
    };

    let title = options
        .title
        .as_deref()
        .unwrap_or("DAG execution timeline — 3-lane gantt");

    let estimated_cap = 4096
        + (timeline.tasks.len()
            + timeline.worker_spans.len()
            + options.compute_spans.len()
            + timeline.external_spans.len()
            + dependency_edges.len())
            * 180;
    let mut svg = String::with_capacity(estimated_cap);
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
    write!(svg, r#"<text x="{LEFT:.0}" y="26" class="title">"#).expect("string write");
    write_xml_escaped(&mut svg, title);
    svg.push_str("</text>\n");
    writeln!(
        svg,
        r#"<text x="{LEFT:.0}" y="45" class="muted">elapsed {} · {} DAG workers · {} logical tasks / {} spans · {} compute shards · {} external spans · unaccounted {} spans / {} · {} dep edges</text>"#,
        svg_time(max_elapsed),
        workers,
        logical_task_count,
        attempt_span_count,
        valid_compute_spans,
        timeline.external_spans.len(),
        unaccounted_count,
        svg_time(unaccounted_time),
        dependency_edges.len(),
    )
    .expect("string write");

    // Second header line: parallel utilization summary & concise bottleneck hints.
    if let Some(stats) = &options.stats {
        let mut hints: Vec<String> = Vec::new();
        if valid_compute_spans > 0 {
            let mut has_untagged = false;
            let mut first_job: Option<u64> = None;
            let mut mixed_jobs = false;
            for span in &options.compute_spans {
                if span.end <= span.start {
                    continue;
                }
                match span.job_id {
                    None => has_untagged = true,
                    Some(id) => match first_job {
                        None => first_job = Some(id),
                        Some(prev) if prev != id => {
                            mixed_jobs = true;
                            break;
                        }
                        Some(_) => {}
                    },
                }
            }
            if !mixed_jobs && !(has_untagged && first_job.is_some()) {
                let compute_summary = summarize_compute_trace(&options.compute_spans);
                if let Some(top_imb) = compute_summary
                    .iter()
                    .filter(|entry| entry.spans > 1 && entry.imbalance > 1.25)
                    .max_by(|a, b| a.imbalance.total_cmp(&b.imbalance))
                {
                    let parent_label = parent_task_id(top_imb.parent)
                        .and_then(|id| task_attempts.get(&id))
                        .and_then(|(t, _)| t.name.as_deref())
                        .map(|n| short_label(n, 16))
                        .unwrap_or_else(|| format!("task#{}", top_imb.parent));
                    hints.push(format!(
                        "compute imbalance {parent_label} {:.2}x",
                        top_imb.imbalance
                    ));
                }
            }
        }
        let total_capacity = mul_duration(max_elapsed, workers);
        if !total_capacity.is_zero() {
            let lock_wait_total: Duration = trace_stats
                .per_worker
                .iter()
                .fold(Duration::ZERO, |acc, w| acc.saturating_add(w.lock_wait));
            let lock_pct = format_pct(lock_wait_total, total_capacity);
            if lock_pct > 5.0 {
                hints.push(format!("lock_wait {lock_pct:.1}%"));
            }
            let unacc_pct = format_pct(unaccounted_time, total_capacity);
            if unacc_pct > 5.0 {
                hints.push(format!("unaccounted {unacc_pct:.1}%"));
            }
        }
        for (_, _, _, ext) in external_by_class.values() {
            if ext.queue_wait > ext.device_service {
                hints.push(format!("{} queue>svc", device_class_label(ext.class)));
            }
        }
        // `stats.idle_time` is measured over the task-timing window `stats.elapsed`
        // (distinct from `max_elapsed` above when external/worker spans outlive tasks).
        let idle_pct = format_pct(stats.idle_time, stats.elapsed);
        write!(
            svg,
            r#"<text x="{LEFT:.0}" y="62" class="muted">util {:.1}% · conc {:.2} · speedup {:.2}x · idle {} ({idle_pct:.1}%) · crit {} ({:.1}%)"#,
            stats.worker_utilization * 100.0,
            stats.mean_concurrency,
            stats.max_speedup,
            svg_time(stats.idle_time),
            svg_time(stats.critical_path),
            stats.critical_path_utilization * 100.0,
        )
        .expect("string write");
        if !hints.is_empty() {
            svg.push_str(" · hint: ");
            for (i, hint) in hints.iter().enumerate() {
                if i > 0 {
                    svg.push_str(", ");
                }
                write_xml_escaped(&mut svg, hint);
            }
        }
        svg.push_str("</text>\n");
    }

    // Legend panel (dynamic height).
    writeln!(
        svg,
        r#"<rect x="{LEFT:.0}" y="{legend_panel_y:.1}" width="{plot_width:.0}" height="{legend_panel_h:.1}" rx="8" class="legend-panel"/>"#
    )
    .expect("string write");
    svg.push_str(&legend_buf);

    // Non-overlapping time range metadata label above the right edge of the plot.
    writeln!(
        svg,
        r#"<text x="{:.1}" y="{:.1}" class="legend-meta" text-anchor="end">time 0 … {}</text>"#,
        LEFT + plot_width,
        top - 12.0,
        svg_time(max_elapsed)
    )
    .expect("string write");

    // Time grid across all rendered tracks with round nice_tick_step ticks.
    if max_elapsed.is_zero() {
        writeln!(
            svg,
            r#"<line x1="{LEFT:.1}" y1="{top:.1}" x2="{LEFT:.1}" y2="{external_bottom:.1}" class="grid"/>"#
        )
        .expect("string write");
        writeln!(
            svg,
            r#"<text x="{LEFT:.1}" y="{:.1}" class="muted" text-anchor="middle">{}</text>"#,
            external_bottom + 15.0,
            svg_time(Duration::ZERO)
        )
        .expect("string write");
    } else {
        let target_ticks = (plot_width / 140.0).round().clamp(4.0, 12.0) as usize;
        let max_ticks = target_ticks.saturating_mul(4).max(16);
        let step = nice_tick_step(max_elapsed, target_ticks);
        if !step.is_zero() {
            let mut tick = Duration::ZERO;
            let mut emitted = 0usize;
            while tick <= max_elapsed && emitted < max_ticks {
                emitted += 1;
                let x = x_at(tick);
                writeln!(
                    svg,
                    r#"<line x1="{x:.1}" y1="{top:.1}" x2="{x:.1}" y2="{external_bottom:.1}" class="grid"/>"#
                )
                .expect("string write");
                writeln!(
                    svg,
                    r#"<text x="{x:.1}" y="{:.1}" class="muted" text-anchor="middle">{}</text>"#,
                    external_bottom + 15.0,
                    svg_time(tick)
                )
                .expect("string write");
                match tick.checked_add(step) {
                    Some(next) if next > tick => tick = next,
                    _ => break,
                }
            }
        }
    }

    // Track 1: DAG CPU Workers.
    writeln!(
        svg,
        r#"<text x="16" y="{:.1}" class="section">DAG CPU workers</text>"#,
        top - 12.0
    )
    .expect("string write");
    for (worker, &(gaps, gap_time)) in unaccounted_by_worker.iter().enumerate().take(workers) {
        let y = top + worker as f64 * LANE;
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
        && !has_valid_worker_spans
        && valid_compute_spans == 0
        && timeline.external_spans.is_empty()
    {
        writeln!(
            svg,
            r#"<text x="{:.1}" y="{:.1}" class="muted">no spans recorded</text>"#,
            LEFT + 12.0,
            top + 16.0
        )
        .expect("string write");
    }

    // Worker scheduler phase background spans with relative display threshold.
    let phase_min = (max_elapsed / 2000).min(Duration::from_micros(10));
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
            WorkerPhase::Scheduler => ("scheduler", "sched"),
            WorkerPhase::Compute | WorkerPhase::Task => continue,
        };
        if span.worker >= workers || span.end <= span.start {
            continue;
        }
        if span.phase != WorkerPhase::Unaccounted && span.end.saturating_sub(span.start) < phase_min
        {
            continue;
        }
        let y = top + span.worker as f64 * LANE + 1.0;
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
        let y = top + worker as f64 * LANE + 1.0;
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

    // Borrowed compute intervals on DAG worker lanes (prefer WorkerPhase::Compute per worker).
    for (worker, intervals) in compute_occupied.iter().enumerate() {
        let y = top + worker as f64 * LANE + 1.0;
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
        let y = top + span.worker as f64 * LANE + 1.0;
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

    // Dependency arrows beneath task bars (leave last attempt's end, enter first attempt's start).
    for &(dependency, dependent) in dependency_edges.as_ref() {
        let (Some((_, source)), Some((target, _))) = (
            task_attempts.get(&dependency),
            task_attempts.get(&dependent),
        ) else {
            continue;
        };
        if source.worker >= workers || target.worker >= workers {
            continue;
        }
        let source_name = task_display_name(source);
        let target_name = task_display_name(target);
        let sx = x_at(source.end).min(LEFT + plot_width);
        let tx = x_at(target.start).clamp(LEFT, LEFT + plot_width);
        let sy = top + source.worker as f64 * LANE + LANE / 2.0;
        let ty = top + target.worker as f64 * LANE + LANE / 2.0;
        let dx = ((tx - sx).abs() * 0.45).max(24.0);
        let is_critical = if use_critical_ids {
            critical_edge_ids.contains(&(dependency, dependent))
        } else {
            critical_edge_names.contains(&(source_name.as_ref(), target_name.as_ref()))
        };
        write!(
            svg,
            r#"<path d="M {sx:.1} {sy:.1} C {:.1} {sy:.1}, {:.1} {ty:.1}, {tx:.1} {ty:.1}" class="{}" marker-end="url(#dep-arrow{})"><title>"#,
            sx + dx,
            tx - dx,
            if is_critical { "dep-critical" } else { "dep" },
            if is_critical { "-critical" } else { "" },
        )
        .expect("string write");
        write_xml_escaped(&mut svg, source_name.as_ref());
        svg.push_str(" → ");
        write_xml_escaped(&mut svg, target_name.as_ref());
        svg.push_str("</title></path>\n");
    }

    // Task bars.
    for task in &timeline.tasks {
        let name = task_display_name(task);
        let name = name.as_ref();
        let y = top + task.worker as f64 * LANE + (LANE - BAR) / 2.0;
        let x1 = x_at(task.start).min(LEFT + plot_width);
        let x2 = x_at(task.end).max(x1 + 1.0).min(LEFT + plot_width);
        let bar_w = (x2 - x1).max(1.0);
        let is_critical = if use_critical_ids {
            critical_id_set.contains(&task.id)
        } else {
            critical_name_set.contains(name)
        };
        write!(
            svg,
            r#"<rect x="{x1:.1}" y="{y:.1}" width="{bar_w:.1}" height="{BAR:.0}" rx="2" class="{}"><title>"#,
            if is_critical { "critical" } else { "bar" },
        )
        .expect("string write");
        write_xml_escaped(&mut svg, name);
        writeln!(
            svg,
            "&#10;id={}&#10;worker {}&#10;attempt {}/{}&#10;start={} end={}&#10;duration={}</title></rect>",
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
            let label_name = if task.attempts > 1 {
                let suffix = format!(" [try {}/{}]", task.attempt, task.attempts);
                let suffix_len = suffix.chars().count();
                if max_chars > suffix_len + 2 {
                    let base = short_label(name, max_chars - suffix_len);
                    format!("{base}{suffix}")
                } else {
                    short_label(name, max_chars)
                }
            } else {
                short_label(name, max_chars)
            };
            write!(
                svg,
                r#"<text x="{:.1}" y="{:.1}" class="bar-label">"#,
                x1 + 4.0,
                y + 11.0,
            )
            .expect("string write");
            write_xml_escaped(&mut svg, &label_name);
            svg.push_str("</text>\n");
        }
    }

    // Track 2: Compute Shards (with greedy sub-rows for concurrent overlaps).
    if !compute_rows.is_empty() {
        writeln!(
            svg,
            r#"<text x="16" y="{:.1}" class="section">Compute shards — caller + workers</text>"#,
            outer_bottom + 26.0
        )
        .expect("string write");
        for (index, worker) in compute_rows.iter().copied().enumerate() {
            let y = compute_row_y[index];
            let (subrows, subrow_count, row_h) = &compute_layouts[index];
            writeln!(
                svg,
                r#"<rect x="{LEFT:.0}" y="{y:.1}" width="{plot_width:.0}" height="{row_h:.1}" class="compute-lane"/>"#
            )
            .expect("string write");
            let label = worker
                .map(|worker| format!("worker-{worker}"))
                .unwrap_or_else(|| "caller".to_string());
            writeln!(svg, r#"<text x="16" y="{:.1}">{label}</text>"#, y + 16.0)
                .expect("string write");
            if let Some(intervals) = compute_busy.get(&worker) {
                let busy_class = if worker.is_none() { "caller" } else { "busy" };
                for &(start, end) in intervals {
                    let x1 = x_at(start).clamp(LEFT, LEFT + plot_width);
                    let x2 = x_at(end).max(x1 + 1.0).min(LEFT + plot_width);
                    writeln!(
                        svg,
                        r#"<rect x="{x1:.1}" y="{:.1}" width="{:.1}" height="{:.1}" class="{busy_class}"><title>{label} busy&#10;start={} end={}</title></rect>"#,
                        y + 1.0,
                        (x2 - x1).max(1.0),
                        row_h - 2.0,
                        svg_time(start),
                        svg_time(end)
                    )
                    .expect("string write");
                }
            }

            let Some(spans) = compute_spans_by_row.get(&worker) else {
                continue;
            };
            for (span_idx, span) in spans.iter().enumerate() {
                if span.end <= span.start {
                    continue;
                }
                let sub = subrows[span_idx];
                let bar_y = if *subrow_count <= 1 {
                    y + (row_h - COMPUTE_BAR_H) / 2.0
                } else {
                    y + 4.0 + sub as f64 * COMPUTE_SUB_STEP
                };
                let x1 = x_at(span.start).min(LEFT + plot_width);
                let x2 = x_at(span.end).max(x1 + 1.0).min(LEFT + plot_width);
                let bar_w = (x2 - x1).max(1.0);
                let parent_cow: Cow<'_, str> = match span.parent {
                    Some(id) => match parent_task_id(id)
                        .and_then(|tid| resolve_parent_task(tid, span.start))
                        .and_then(|task| task.name.as_deref())
                    {
                        Some(name) => Cow::Borrowed(name),
                        None => Cow::Owned(format!("task#{id}")),
                    },
                    None => Cow::Borrowed("<unknown>"),
                };
                let parent = parent_cow.as_ref();
                let class = if span.worker.is_none() {
                    "caller"
                } else {
                    match span.lane {
                        0 => "compute-0",
                        1 => "compute-1",
                        _ => "caller",
                    }
                };
                write!(
                    svg,
                    r#"<rect x="{x1:.1}" y="{bar_y:.1}" width="{bar_w:.1}" height="{COMPUTE_BAR_H:.0}" rx="2" class="{class}"><title>"#,
                )
                .expect("string write");
                write_xml_escaped(&mut svg, parent);
                writeln!(
                    svg,
                    "&#10;{label} · lane {} · shard {}&#10;start={} end={}&#10;duration={}</title></rect>",
                    span.lane,
                    span.shard,
                    svg_time(span.start),
                    svg_time(span.end),
                    svg_time(span.end.saturating_sub(span.start)),
                )
                .expect("string write");
                if bar_w > 60.0 {
                    let max_chars = ((bar_w - 8.0) / 5.8).floor().clamp(1.0, 28.0) as usize;
                    let text = short_label(&format!("{parent}#{}", span.shard), max_chars);
                    write!(
                        svg,
                        r#"<text x="{:.1}" y="{:.1}" class="bar-label">"#,
                        x1 + 4.0,
                        bar_y + 9.0,
                    )
                    .expect("string write");
                    write_xml_escaped(&mut svg, &text);
                    svg.push_str("</text>\n");
                } else if span.worker.is_none() && bar_w > 36.0 {
                    writeln!(
                        svg,
                        r#"<text x="{:.1}" y="{:.1}" class="bar-label">caller</text>"#,
                        x1 + 4.0,
                        bar_y + 9.0
                    )
                    .expect("string write");
                }
            }
        }
    }

    // Track 3: External Devices (Hetero) with greedy sub-rows for concurrent overlaps.
    if !external_classes.is_empty() {
        writeln!(
            svg,
            r#"<text x="16" y="{:.1}" class="section">External devices (hetero)</text>"#,
            compute_bottom + 26.0
        )
        .expect("string write");
        for (index, &class) in external_classes.iter().enumerate() {
            let y = ext_row_y[index];
            let (subrows, subrow_count, row_h) = &ext_layouts[index];
            writeln!(
                svg,
                r#"<rect x="{LEFT:.0}" y="{y:.1}" width="{plot_width:.0}" height="{row_h:.1}" class="ext-lane"/>"#
            )
            .expect("string write");
            let class_label = device_class_label(class);
            write!(svg, r#"<text x="16" y="{:.1}">"#, y + 16.0).expect("string write");
            write_xml_escaped(&mut svg, &class_label);
            svg.push_str("</text>\n");

            let Some((spans, durations, _, _)) = external_by_class.get(&class) else {
                continue;
            };
            for (span_idx, span) in spans.iter().enumerate() {
                let sub = subrows[span_idx];
                let bar_y = if *subrow_count <= 1 {
                    y + (row_h - BAR) / 2.0
                } else {
                    y + 4.0 + sub as f64 * EXT_SUB_STEP
                };
                let (queue_wait, device_service, wake_delay, total) = durations[span_idx];
                let (norm_submitted, norm_started, norm_completed, norm_woken) =
                    normalize_external_span(span);
                let task_label: Cow<'_, str> = match task_attempts
                    .get(&span.task)
                    .and_then(|(t, _)| t.name.as_deref())
                {
                    Some(name) => Cow::Borrowed(name),
                    None => Cow::Owned(format!("task#{}", span.task)),
                };
                let task_label = task_label.as_ref();
                let status = if span.succeeded { "ok" } else { "failed" };

                // Queue wait segment (submitted_at -> started_at).
                if let Some(started) = norm_started
                    && started > norm_submitted
                {
                    let qx1 = x_at(norm_submitted).clamp(LEFT, LEFT + plot_width);
                    let qx2 = x_at(started).max(qx1 + 1.0).min(LEFT + plot_width);
                    write!(
                        svg,
                        r#"<rect x="{qx1:.1}" y="{bar_y:.1}" width="{:.1}" height="{BAR:.0}" rx="2" class="ext-queue"><title>"#,
                        (qx2 - qx1).max(1.0),
                    )
                    .expect("string write");
                    write_xml_escaped(&mut svg, task_label);
                    svg.push_str(" (");
                    write_xml_escaped(&mut svg, &class_label);
                    writeln!(
                        svg,
                        ") queue_wait&#10;submitted={} started={} wait={}</title></rect>",
                        svg_time(norm_submitted),
                        svg_time(started),
                        svg_time(queue_wait),
                    )
                    .expect("string write");
                }

                // Device service segment (started_at/submitted_at -> completed_at).
                let service_start = norm_started.unwrap_or(norm_submitted);
                let sx1 = x_at(service_start).clamp(LEFT, LEFT + plot_width);
                let sx2 = x_at(norm_completed).max(sx1 + 1.0).min(LEFT + plot_width);
                let sw = (sx2 - sx1).max(1.0);
                let service_class = if span.succeeded {
                    device_service_class(class)
                } else {
                    "ext-failed"
                };
                write!(
                    svg,
                    r#"<rect x="{sx1:.1}" y="{bar_y:.1}" width="{sw:.1}" height="{BAR:.0}" rx="2" class="{service_class}"><title>"#,
                )
                .expect("string write");
                write_xml_escaped(&mut svg, task_label);
                svg.push_str(" (");
                write_xml_escaped(&mut svg, &class_label);
                writeln!(
                    svg,
                    ") [{status}]&#10;started={} completed={}&#10;queue={} service={} wake={} total={}</title></rect>",
                    svg_time(service_start),
                    svg_time(norm_completed),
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
                        short_label(task_label, max_chars)
                    } else {
                        format!("! {}", short_label(task_label, max_chars.saturating_sub(2)))
                    };
                    write!(
                        svg,
                        r#"<text x="{:.1}" y="{:.1}" class="{text_class}">"#,
                        sx1 + 4.0,
                        bar_y + 11.0,
                    )
                    .expect("string write");
                    write_xml_escaped(&mut svg, &inner);
                    svg.push_str("</text>\n");
                }

                // Wake delay segment (completed_at -> woken_at).
                if norm_woken > norm_completed {
                    let wx1 = x_at(norm_completed).clamp(LEFT, LEFT + plot_width);
                    let wx2 = x_at(norm_woken).max(wx1 + 1.0).min(LEFT + plot_width);
                    write!(
                        svg,
                        r#"<rect x="{wx1:.1}" y="{bar_y:.1}" width="{:.1}" height="{BAR:.0}" rx="1" class="ext-wake"><title>"#,
                        (wx2 - wx1).max(1.0),
                    )
                    .expect("string write");
                    write_xml_escaped(&mut svg, task_label);
                    svg.push_str(" (");
                    write_xml_escaped(&mut svg, &class_label);
                    writeln!(
                        svg,
                        ") wake_delay&#10;completed={} woken={} delay={}</title></rect>",
                        svg_time(norm_completed),
                        svg_time(norm_woken),
                        svg_time(wake_delay),
                    )
                    .expect("string write");
                }
            }
        }
    }

    let mut summary_cursor = external_bottom + 30.0;
    if !wrapped_external_lines.is_empty() {
        writeln!(
            svg,
            r#"<text x="16" y="{summary_cursor:.1}" class="section">External device totals (cumulative across concurrent spans)</text>"#
        )
        .expect("string write");
        for (index, line) in wrapped_external_lines.iter().enumerate() {
            let y = summary_cursor + 13.0 + index as f64 * 13.0;
            write!(svg, r#"<text x="16" y="{y:.1}" class="muted">"#).expect("string write");
            write_xml_escaped(&mut svg, line);
            svg.push_str("</text>\n");
        }
        summary_cursor += external_summary_height;
    }

    if !wrapped_worker_lines.is_empty() {
        writeln!(
            svg,
            r#"<text x="16" y="{summary_cursor:.1}" class="section">Worker phase totals</text>"#
        )
        .expect("string write");
        for (index, line) in wrapped_worker_lines.iter().enumerate() {
            let y = summary_cursor + 13.0 + index as f64 * 13.0;
            write!(svg, r#"<text x="16" y="{y:.1}" class="muted">"#).expect("string write");
            write_xml_escaped(&mut svg, line);
            svg.push_str("</text>\n");
        }
    }

    let mut footer_parts = vec![
        "gray arrows = start-gating",
        "red arrows/bars = critical path",
    ];
    if !compute_rows.is_empty() {
        footer_parts.push("compute rows = caller + workers");
    }
    if !external_classes.is_empty() {
        footer_parts.push("external rows = queue / device service / wake delay");
    }
    writeln!(
        svg,
        r#"<text x="{LEFT:.0}" y="{:.1}" class="muted">{}</text>"#,
        height - 18.0,
        footer_parts.join(" · ")
    )
    .expect("string write");
    svg.push_str("</svg>\n");
    svg
}
