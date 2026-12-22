//! Pure SVG formatting and palette helpers for Gantt timeline rendering.

use std::fmt::Write as _;
use std::time::Duration;

/// SVG `<defs>` marker definitions for dependency and critical-path arrows.
pub(crate) const SVG_DEFS: &str = "\
<defs>\
<marker id=\"dep-arrow\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" \
markerWidth=\"6\" markerHeight=\"6\" orient=\"auto-start-reverse\">\
<path d=\"M 0 0 L 10 5 L 0 10 z\" fill=\"#94a3b8\"/></marker>\
<marker id=\"dep-arrow-critical\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" \
markerWidth=\"6\" markerHeight=\"6\" orient=\"auto-start-reverse\">\
<path d=\"M 0 0 L 10 5 L 0 10 z\" fill=\"#ef4444\"/></marker>\
</defs>";

/// Default light and `@media (prefers-color-scheme: dark)` stylesheet for timeline SVGs.
pub(crate) const TIMELINE_STYLE_CSS: &str = r#"<style>
.timeline{
  --bg:#ffffff;--ink:#1f2937;--muted:#64748b;
  --lane:#ffffff;--lane-line:#e5e7eb;--compute-lane:#ffffff;--compute-line:#e2e8f0;
  --grid:#e5e7eb;--panel:#f8fafc;--panel-line:#dbe2ea;
  --busy:#bfdbfe;--busy-line:#93c5fd;--borrowed:#fde68a;--borrowed-line:#f59e0b;
  --parked:#e2e8f0;--parked-line:#cbd5e1;--jobwait:#ede9fe;--jobwait-line:#8b5cf6;--skipped:#ddd6fe;--skipped-line:#c4b5fd;
  --unaccounted:#fee2e2;--unaccounted-line:#ef4444;--readyscan:#fef3c7;--readyscan-line:#f59e0b;
  --claim:#99f6e4;--claim-line:#14b8a6;--dispatch:#bae6fd;--dispatch-line:#0ea5e9;
  --finalize:#fbcfe8;--finalize-line:#ec4899;--lease:#e9d5ff;--lease-line:#a855f7;
  --lockwait:#fecaca;--lockwait-line:#f87171;--jobhandoff:#c7d2fe;--jobhandoff-line:#6366f1;
  --wake:#fde047;--wake-line:#eab308;--critical:#ef4444;--bar:#3b82f6;--dep:#94a3b8;
  --skipcheck:#fde68a;--skipcheck-line:#d97706;--computeprobe:#dbeafe;--computeprobe-line:#3b82f6;
  --scheduledout:#e2e8f0;--scheduledout-line:#94a3b8;
}
@media (prefers-color-scheme: dark){
  .timeline{
    --bg:#0b1220;--ink:#e6edf7;--muted:#93a4b8;
    --lane:#0f1a2a;--lane-line:#22304a;--compute-lane:#0b1421;--compute-line:#1d2b3f;
    --grid:#22304a;--panel:#111c2e;--panel-line:#26364e;
    --busy:#1e3a8a;--busy-line:#60a5fa;--borrowed:#713f12;--borrowed-line:#fbbf24;
    --parked:#1e293b;--parked-line:#64748b;--jobwait:#2e1065;--jobwait-line:#a78bfa;--skipped:#3b2a63;--skipped-line:#a78bfa;
    --unaccounted:#641a1a;--unaccounted-line:#f87171;--readyscan:#4a3512;--readyscan-line:#fbbf24;
    --claim:#0f3d3a;--claim-line:#2dd4bf;--dispatch:#0c3347;--dispatch-line:#38bdf8;
    --finalize:#4a1e35;--finalize-line:#f472b6;--lease:#3b1e57;--lease-line:#c084fc;
    --lockwait:#4a1a1a;--lockwait-line:#fb7185;--jobhandoff:#26295e;--jobhandoff-line:#818cf8;
    --wake:#4a3a06;--wake-line:#facc15;--critical:#f87171;--bar:#60a5fa;--dep:#64748b;
    --skipcheck:#5b3a08;--skipcheck-line:#f59e0b;--computeprobe:#1e3a5f;--computeprobe-line:#60a5fa;
    --scheduledout:#26313f;--scheduledout-line:#64748b;
  }
}
.timeline text{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;fill:var(--ink)}
.timeline .title{font-size:15px;font-weight:600;fill:var(--ink)}
.timeline .bg{fill:var(--bg)}
.timeline .lane{fill:var(--lane);stroke:var(--lane-line)}
.timeline .compute-lane{fill:var(--compute-lane);stroke:var(--compute-line)}
.timeline .busy{fill:var(--busy);fill-opacity:.95;stroke:var(--busy-line)}
.timeline .borrowed{fill:var(--borrowed);fill-opacity:.95;stroke:var(--borrowed-line)}
.timeline .parked{fill:var(--parked);fill-opacity:.8;stroke:var(--parked-line)}
.timeline .jobwait{fill:var(--jobwait);fill-opacity:.85;stroke:var(--jobwait-line)}
.timeline .skipped{fill:var(--skipped);fill-opacity:.55;stroke:var(--skipped-line)}
.timeline .unaccounted{fill:var(--unaccounted);fill-opacity:.75;stroke:var(--unaccounted-line);stroke-width:.8}
.timeline .readyscan{fill:var(--readyscan);fill-opacity:.55;stroke:var(--readyscan-line)}
.timeline .claim{fill:var(--claim);fill-opacity:.75;stroke:var(--claim-line)}
.timeline .dispatch{fill:var(--dispatch);fill-opacity:.7;stroke:var(--dispatch-line)}
.timeline .finalize{fill:var(--finalize);fill-opacity:.55;stroke:var(--finalize-line)}
.timeline .lease{fill:var(--lease);fill-opacity:.55;stroke:var(--lease-line)}
.timeline .lockwait{fill:var(--lockwait);fill-opacity:.55;stroke:var(--lockwait-line)}
.timeline .jobhandoff{fill:var(--jobhandoff);fill-opacity:.6;stroke:var(--jobhandoff-line)}
.timeline .wake{fill:var(--wake);fill-opacity:.55;stroke:var(--wake-line)}
.timeline .skipcheck{fill:var(--skipcheck);fill-opacity:.55;stroke:var(--skipcheck-line)}
.timeline .computeprobe{fill:var(--computeprobe);fill-opacity:.55;stroke:var(--computeprobe-line)}
.timeline .scheduledout{fill:var(--scheduledout);fill-opacity:.55;stroke:var(--scheduledout-line)}
.timeline .unaccounted-label{fill:var(--unaccounted-line);font-size:8px}
.timeline .phase-label{fill:var(--ink);font-size:8px}
.timeline .grid{stroke:var(--grid);stroke-dasharray:2 3}
.timeline .bar{fill:var(--bar);fill-opacity:.9}
.timeline .critical{fill:var(--critical);fill-opacity:.95}
.timeline .bar-label{fill:#ffffff;font-size:9px}
.timeline .muted{fill:var(--muted);font-size:10px}
.timeline .dep{fill:none;stroke:var(--dep);stroke-opacity:.55;stroke-width:1.2}
.timeline .dep-critical{fill:none;stroke:var(--critical);stroke-opacity:.82;stroke-width:1.8}
.timeline .compute-0{fill:#0ea5e9;fill-opacity:.78}
.timeline .compute-1{fill:#f59e0b;fill-opacity:.78}
.timeline .caller{fill:#22c55e;fill-opacity:.78}
.timeline .section{font-weight:600;font-size:12px;fill:var(--ink)}
.timeline .legend-panel{fill:var(--panel);stroke:var(--panel-line);stroke-width:1}
.timeline .legend-group{fill:var(--muted);font-size:9px;font-weight:600;letter-spacing:.08em}
.timeline .legend-text{fill:var(--ink);font-size:10px}
.timeline .legend-swatch{stroke-width:.9}
.timeline .legend-meta{fill:var(--muted);font-size:9px}
</style>"#;

/// Escape XML special characters for safe embedding inside SVG text and attributes.
pub(crate) fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Shorten a task/path label to at most `max_chars` Unicode scalar values,
/// keeping the leaf segment after the last `/` and truncating on UTF-8 char boundaries.
pub(crate) fn short_label(name: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let leaf = name.rsplit('/').next().unwrap_or(name);
    if leaf.chars().count() > max_chars {
        let mut out: String = leaf.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    } else {
        leaf.to_string()
    }
}

/// Format a duration for SVG labels and tooltips (`0.000ms`, `1.234ms`, or `12.345µs`).
pub(crate) fn svg_time(duration: Duration) -> String {
    if duration.is_zero() {
        "0.000ms".to_string()
    } else if duration.as_millis() > 0 {
        format!("{:.3}ms", duration.as_secs_f64() * 1000.0)
    } else {
        format!("{:.3}µs", duration.as_secs_f64() * 1_000_000.0)
    }
}

/// A single swatch + label entry in an SVG legend row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LegendItem {
    pub label: &'static str,
    pub color: &'static str,
    pub stroke: Option<&'static str>,
}

/// Emit a horizontal legend row (wrapping to the next line when `width` is exceeded).
pub(crate) fn write_legend_row(
    svg: &mut String,
    x: f64,
    y: f64,
    width: f64,
    items: &[LegendItem],
) {
    const SWATCH_W: f64 = 14.0;
    const SWATCH_H: f64 = 9.0;
    const LABEL_OFFSET: f64 = 19.0;
    const CHAR_WIDTH: f64 = 5.8;
    const ITEM_GAP: f64 = 20.0;
    const ROW_HEIGHT: f64 = 16.0;

    let mut cursor_x = x;
    let mut cursor_y = y;
    let right_edge = x + width;

    for item in items {
        let item_width = LABEL_OFFSET + item.label.chars().count() as f64 * CHAR_WIDTH + ITEM_GAP;
        if width > 0.0 && cursor_x > x && cursor_x + item_width - ITEM_GAP > right_edge {
            cursor_x = x;
            cursor_y += ROW_HEIGHT;
        }
        let rect_y = cursor_y - 8.0;
        let escaped = xml_escape(item.label);
        match item.stroke {
            Some(stroke) => {
                writeln!(
                    svg,
                    r#"<rect x="{cursor_x:.1}" y="{rect_y:.1}" width="{SWATCH_W:.0}" height="{SWATCH_H:.0}" rx="2" fill="{}" stroke="{stroke}" class="legend-swatch"/><text x="{:.1}" y="{cursor_y:.1}" class="legend-text">{escaped}</text>"#,
                    item.color,
                    cursor_x + LABEL_OFFSET,
                )
                .expect("string write");
            }
            None => {
                writeln!(
                    svg,
                    r#"<rect x="{cursor_x:.1}" y="{rect_y:.1}" width="{SWATCH_W:.0}" height="{SWATCH_H:.0}" rx="2" fill="{}" class="legend-swatch"/><text x="{:.1}" y="{cursor_y:.1}" class="legend-text">{escaped}</text>"#,
                    item.color,
                    cursor_x + LABEL_OFFSET,
                )
                .expect("string write");
            }
        }
        cursor_x += item_width;
    }
}

/// Return `(fill, stroke)` hex colors for a worker/compute/scheduler phase name.
pub(crate) fn phase_color(name: &str) -> (&'static str, &'static str) {
    match name.to_ascii_lowercase().as_str() {
        "busy" | "task" => ("#bfdbfe", "#93c5fd"),
        "critical" => ("#ef4444", "#dc2626"),
        "bar" => ("#3b82f6", "#2563eb"),
        "borrowed" | "compute" => ("#fde68a", "#f59e0b"),
        "compute-0" | "compute0" => ("#0ea5e9", "#0284c7"),
        "compute-1" | "compute1" => ("#f59e0b", "#d97706"),
        "caller" => ("#22c55e", "#16a34a"),
        "parked" => ("#e2e8f0", "#cbd5e1"),
        "jobwait" | "job_wait" => ("#ede9fe", "#8b5cf6"),
        "skipped" | "skip" => ("#ddd6fe", "#c4b5fd"),
        "skipcheck" | "skip_check" => ("#fde68a", "#d97706"),
        "computeprobe" | "compute_probe" => ("#dbeafe", "#3b82f6"),
        "scheduledout" | "scheduled_out" | "offcpu" => ("#e2e8f0", "#94a3b8"),
        "unaccounted" => ("#fee2e2", "#ef4444"),
        "readyscan" | "ready_scan" | "scan" => ("#fef3c7", "#f59e0b"),
        "claim" => ("#99f6e4", "#14b8a6"),
        "dispatch" => ("#bae6fd", "#0ea5e9"),
        "finalize" => ("#fbcfe8", "#ec4899"),
        "lease" => ("#e9d5ff", "#a855f7"),
        "lockwait" | "lock_wait" | "lock" => ("#fecaca", "#f87171"),
        "jobhandoff" | "job_handoff" | "handoff" => ("#c7d2fe", "#6366f1"),
        "wake" => ("#fde047", "#eab308"),
        _ => ("#e2e8f0", "#94a3b8"),
    }
}
