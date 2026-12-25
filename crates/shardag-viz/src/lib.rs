//! Profiling aggregation, parallel efficiency metrics, timelines, and 3-lane Gantt SVG rendering.

pub mod parallel;
pub mod profile;
pub mod svg;
mod svg_helpers;

pub use parallel::{
    ComputeParentStats, DagParallelProfile, DagParallelSample, DagParallelSnapshot,
    DagParallelStats, DagTimeline, DagTimelineSegment, DagTimelineTask, DagWorkerStat,
    ExternalClassStats, ExternalTraceStats, WorkerTraceStats, WorkerTraceWorkerStat,
    summarize_compute_trace, summarize_compute_trace_for_job,
};
pub use profile::{DagGroupStats, DagNodeStats, DagProfile, DagProfileSnapshot};
pub use svg::{SvgOptions, render_run_svg, render_run_svg_with_workers, render_timeline_svg};
