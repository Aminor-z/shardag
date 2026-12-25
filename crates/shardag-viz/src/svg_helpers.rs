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
<path d=\"M 0 0 L 10 5 L 0 10 z\" fill=\"#dc2626\"/></marker>\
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
  --wake:#fde047;--wake-line:#eab308;--critical:#dc2626;--bar:#2563eb;--dep:#94a3b8;
  --skipcheck:#fde68a;--skipcheck-line:#d97706;--computeprobe:#dbeafe;--computeprobe-line:#3b82f6;
  --scheduler:#e0f2fe;--scheduler-line:#7dd3fc;
  --scheduledout:#e2e8f0;--scheduledout-line:#94a3b8;
  --compute-0:#0284c7;--compute-0-line:#0369a1;
  --compute-1:#b45309;--compute-1-line:#92400e;
  --caller:#15803d;--caller-line:#166534;
  --ext-gpu:#7c3aed;--ext-gpu-line:#5b21b6;
  --ext-disk:#0f766e;--ext-disk-line:#115e59;
  --ext-net:#c2410c;--ext-net-line:#9a3412;
  --ext-custom:#be185d;--ext-custom-line:#9d174d;
  --ext-wake:#fde047;--ext-wake-line:#ca8a04;
  --bar-label:#ffffff;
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
    --wake:#713f12;--wake-line:#facc15;--critical:#b91c1c;--bar:#1d4ed8;--dep:#64748b;
    --skipcheck:#5b3a08;--skipcheck-line:#f59e0b;--computeprobe:#1e3a5f;--computeprobe-line:#60a5fa;
    --scheduler:#172554;--scheduler-line:#38bdf8;
    --scheduledout:#26313f;--scheduledout-line:#64748b;
    --compute-0:#0369a1;--compute-0-line:#38bdf8;
    --compute-1:#b45309;--compute-1-line:#fbbf24;
    --caller:#15803d;--caller-line:#4ade80;
    --ext-gpu:#6d28d9;--ext-gpu-line:#a78bfa;
    --ext-disk:#0f766e;--ext-disk-line:#2dd4bf;
    --ext-net:#c2410c;--ext-net-line:#fb923c;
    --ext-custom:#9d174d;--ext-custom-line:#f472b6;
    --ext-wake:#854d0e;--ext-wake-line:#facc15;
    --bar-label:#f8fafc;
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
.timeline .scheduler{fill:var(--scheduler);fill-opacity:.55;stroke:var(--scheduler-line)}
.timeline .scheduledout{fill:var(--scheduledout);fill-opacity:.55;stroke:var(--scheduledout-line)}
.timeline .unaccounted-label{fill:var(--unaccounted-line);font-size:8px}
.timeline .phase-label{fill:var(--ink);font-size:8px}
.timeline .grid{stroke:var(--grid);stroke-dasharray:2 3}
.timeline .bar{fill:var(--bar);fill-opacity:.9}
.timeline .critical{fill:var(--critical);fill-opacity:.95}
.timeline .bar-label{fill:var(--bar-label);font-size:9px}
.timeline .muted{fill:var(--muted);font-size:10px}
.timeline .dep{fill:none;stroke:var(--dep);stroke-opacity:.55;stroke-width:1.2}
.timeline .dep-critical{fill:none;stroke:var(--critical);stroke-opacity:.82;stroke-width:1.8}
.timeline .compute-0{fill:var(--compute-0);fill-opacity:.92;stroke:var(--compute-0-line)}
.timeline .compute-1{fill:var(--compute-1);fill-opacity:.92;stroke:var(--compute-1-line)}
.timeline .caller{fill:var(--caller);fill-opacity:.92;stroke:var(--caller-line)}
.timeline .ext-service-gpu{fill:var(--ext-gpu);fill-opacity:.92;stroke:var(--ext-gpu-line);stroke-width:1}
.timeline .ext-service-disk{fill:var(--ext-disk);fill-opacity:.92;stroke:var(--ext-disk-line);stroke-width:1}
.timeline .ext-service-net{fill:var(--ext-net);fill-opacity:.92;stroke:var(--ext-net-line);stroke-width:1}
.timeline .ext-service-custom{fill:var(--ext-custom);fill-opacity:.92;stroke:var(--ext-custom-line);stroke-width:1}
.timeline .ext-wake{fill:var(--ext-wake);fill-opacity:.8;stroke:var(--ext-wake-line);stroke-width:.8}
.timeline .section{font-weight:600;font-size:12px;fill:var(--ink)}
.timeline .legend-panel{fill:var(--panel);stroke:var(--panel-line);stroke-width:1}
.timeline .legend-group{fill:var(--muted);font-size:9px;font-weight:600;letter-spacing:.08em}
.timeline .legend-text{fill:var(--ink);font-size:10px}
.timeline .legend-swatch{stroke-width:.9}
.timeline .legend-meta{fill:var(--muted);font-size:9px}
</style>"#;

/// Escape XML special characters directly into `out` with a bulk fast path.
pub(crate) fn write_xml_escaped(out: &mut String, text: &str) {
    let bytes = text.as_bytes();
    let mut last = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let escaped = match b {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'"' => "&quot;",
            b'\'' => "&apos;",
            // Drop illegal XML 1.0 C0 control characters (keep tab/LF/CR).
            0x00..=0x08 | 0x0b | 0x0c | 0x0e..=0x1f => "",
            _ => continue,
        };
        if last < i {
            out.push_str(&text[last..i]);
        }
        out.push_str(escaped);
        last = i + 1;
    }
    if last < text.len() {
        out.push_str(&text[last..]);
    }
}

/// Escape XML special characters for safe embedding inside SVG text and attributes.
#[cfg(test)]
pub(crate) fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    write_xml_escaped(&mut out, text);
    out
}

/// Shorten a task/path label to at most `max_chars` Unicode scalar values,
/// keeping the leaf segment after the last `/` and truncating on UTF-8 char boundaries.
pub(crate) fn short_label(name: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let trimmed = name.trim_end_matches('/');
    let leaf = trimmed.rsplit('/').next().unwrap_or(trimmed);
    let mut iter = leaf.char_indices();
    if let Some((cut_idx, _)) = iter.nth(max_chars.saturating_sub(1)) {
        if iter.next().is_some() {
            let mut out = String::with_capacity(cut_idx + '…'.len_utf8());
            out.push_str(&leaf[..cut_idx]);
            out.push('…');
            return out;
        }
    }
    leaf.to_string()
}

/// Format a duration for SVG labels and tooltips across `ns`, `µs`, `ms`, `s`, and `m s`.
/// Handles rounding rollovers so e.g. `999_999_999ns` renders as `1.000s` rather than `1000.000ms`.
pub(crate) fn svg_time(duration: Duration) -> String {
    if duration.is_zero() {
        return "0ms".to_string();
    }
    let nanos = duration.as_nanos();
    if nanos < 1_000 {
        format!("{nanos}ns")
    } else if nanos < 999_999_500 {
        if nanos < 999_500 {
            let us = (nanos as f64) / 1_000.0;
            format!("{us:.3}µs")
        } else {
            let ms = (nanos as f64) / 1_000_000.0;
            format!("{ms:.3}ms")
        }
    } else if nanos < 60_000_000_000 {
        let s = (nanos as f64) / 1_000_000_000.0;
        if s < 59.9995 {
            format!("{s:.3}s")
        } else {
            "1m 0s".to_string()
        }
    } else {
        let total_secs = duration.as_secs();
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        let frac_ms = duration.subsec_millis();
        if frac_ms == 0 {
            format!("{mins}m {secs}s")
        } else {
            format!("{mins}m {secs}.{frac_ms:03}s")
        }
    }
}

/// Pick a clean round tick step (1, 2, or 5 × 10ⁿ ns) near `total / target_ticks`.
pub(crate) fn nice_tick_step(total: Duration, target_ticks: usize) -> Duration {
    let total_ns = total.as_nanos();
    if total_ns == 0 || target_ticks == 0 {
        return Duration::ZERO;
    }
    let raw = (total_ns as f64) / (target_ticks as f64);
    if !raw.is_finite() || raw <= 1.0 {
        return Duration::from_nanos(1);
    }
    let exp = raw.log10().floor();
    let base = 10f64.powf(exp);
    let frac = raw / base;
    let nice = if frac <= 1.0 {
        1.0
    } else if frac <= 2.0 {
        2.0
    } else if frac <= 5.0 {
        5.0
    } else {
        10.0
    };
    let step_ns = (nice * base).round().max(1.0);
    if step_ns <= u64::MAX as f64 {
        Duration::from_nanos(step_ns as u64)
    } else {
        let step_secs = (step_ns / 1_000_000_000.0).ceil().min(u64::MAX as f64) as u64;
        Duration::from_secs(step_secs.max(1))
    }
}

/// A single swatch + label entry in an SVG legend row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LegendItem {
    pub label: &'static str,
    pub color: &'static str,
    pub stroke: Option<&'static str>,
    /// Optional CSS class applied to the swatch so light/dark themes stay synchronized with bars.
    pub class: Option<&'static str>,
}

/// Emit a horizontal legend row (wrapping to the next line when `width` is exceeded).
///
/// Returns the bottom `y` coordinate of the last rendered row so callers can size
/// the surrounding legend panel dynamically without overlap.
pub(crate) fn write_legend_row(
    svg: &mut String,
    x: f64,
    y: f64,
    width: f64,
    items: &[LegendItem],
) -> f64 {
    const SWATCH_W: f64 = 14.0;
    const SWATCH_H: f64 = 9.0;
    const LABEL_OFFSET: f64 = 19.0;
    const CHAR_WIDTH: f64 = 5.8;
    const ITEM_GAP: f64 = 18.0;
    const ROW_HEIGHT: f64 = 16.0;

    if items.is_empty() {
        return y;
    }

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
        write!(
            svg,
            r#"<rect x="{cursor_x:.1}" y="{rect_y:.1}" width="{SWATCH_W:.0}" height="{SWATCH_H:.0}" rx="2" fill="{}""#,
            item.color,
        )
        .expect("string write");
        if let Some(stroke) = item.stroke {
            write!(svg, r#" stroke="{stroke}""#).expect("string write");
        }
        if let Some(class) = item.class {
            write!(svg, r#" class="legend-swatch {class}""#).expect("string write");
        } else {
            svg.push_str(r#" class="legend-swatch""#);
        }
        write!(
            svg,
            r#"/><text x="{:.1}" y="{cursor_y:.1}" class="legend-text">"#,
            cursor_x + LABEL_OFFSET,
        )
        .expect("string write");
        write_xml_escaped(svg, item.label);
        svg.push_str("</text>\n");
        cursor_x += item_width;
    }
    cursor_y + 3.0
}

/// Return `(fill, stroke)` hex colors for a worker/compute/scheduler phase name.
pub(crate) fn phase_color(name: &str) -> (&'static str, &'static str) {
    if name.eq_ignore_ascii_case("busy") || name.eq_ignore_ascii_case("task") {
        ("#bfdbfe", "#93c5fd")
    } else if name.eq_ignore_ascii_case("critical") {
        ("#dc2626", "#b91c1c")
    } else if name.eq_ignore_ascii_case("bar") {
        ("#2563eb", "#1d4ed8")
    } else if name.eq_ignore_ascii_case("borrowed") || name.eq_ignore_ascii_case("compute") {
        ("#fde68a", "#f59e0b")
    } else if name.eq_ignore_ascii_case("compute-0") || name.eq_ignore_ascii_case("compute0") {
        ("#0284c7", "#0369a1")
    } else if name.eq_ignore_ascii_case("compute-1") || name.eq_ignore_ascii_case("compute1") {
        ("#b45309", "#92400e")
    } else if name.eq_ignore_ascii_case("caller") {
        ("#15803d", "#166534")
    } else if name.eq_ignore_ascii_case("parked") {
        ("#e2e8f0", "#cbd5e1")
    } else if name.eq_ignore_ascii_case("jobwait") || name.eq_ignore_ascii_case("job_wait") {
        ("#ede9fe", "#8b5cf6")
    } else if name.eq_ignore_ascii_case("skipped") || name.eq_ignore_ascii_case("skip") {
        ("#ddd6fe", "#c4b5fd")
    } else if name.eq_ignore_ascii_case("skipcheck") || name.eq_ignore_ascii_case("skip_check") {
        ("#fde68a", "#d97706")
    } else if name.eq_ignore_ascii_case("computeprobe")
        || name.eq_ignore_ascii_case("compute_probe")
    {
        ("#dbeafe", "#3b82f6")
    } else if name.eq_ignore_ascii_case("scheduler") || name.eq_ignore_ascii_case("sched") {
        ("#e0f2fe", "#7dd3fc")
    } else if name.eq_ignore_ascii_case("scheduledout")
        || name.eq_ignore_ascii_case("scheduled_out")
        || name.eq_ignore_ascii_case("offcpu")
    {
        ("#e2e8f0", "#94a3b8")
    } else if name.eq_ignore_ascii_case("unaccounted") {
        ("#fee2e2", "#ef4444")
    } else if name.eq_ignore_ascii_case("readyscan")
        || name.eq_ignore_ascii_case("ready_scan")
        || name.eq_ignore_ascii_case("scan")
    {
        ("#fef3c7", "#f59e0b")
    } else if name.eq_ignore_ascii_case("claim") {
        ("#99f6e4", "#14b8a6")
    } else if name.eq_ignore_ascii_case("dispatch") {
        ("#bae6fd", "#0ea5e9")
    } else if name.eq_ignore_ascii_case("finalize") {
        ("#fbcfe8", "#ec4899")
    } else if name.eq_ignore_ascii_case("lease") {
        ("#e9d5ff", "#a855f7")
    } else if name.eq_ignore_ascii_case("lockwait")
        || name.eq_ignore_ascii_case("lock_wait")
        || name.eq_ignore_ascii_case("lock")
    {
        ("#fecaca", "#f87171")
    } else if name.eq_ignore_ascii_case("jobhandoff")
        || name.eq_ignore_ascii_case("job_handoff")
        || name.eq_ignore_ascii_case("handoff")
    {
        ("#c7d2fe", "#6366f1")
    } else if name.eq_ignore_ascii_case("wake") {
        ("#fde047", "#eab308")
    } else {
        ("#e2e8f0", "#94a3b8")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_time_formats_all_scales() {
        let cases = [
            (Duration::ZERO, "0ms"),
            (Duration::from_nanos(1), "1ns"),
            (Duration::from_nanos(500), "500ns"),
            (Duration::from_nanos(999), "999ns"),
            (Duration::from_nanos(1_000), "1.000µs"),
            (Duration::from_nanos(1_500), "1.500µs"),
            (Duration::from_nanos(999_499), "999.499µs"),
            (Duration::from_nanos(999_500), "1.000ms"),
            (Duration::from_micros(2_345), "2.345ms"),
            (Duration::from_nanos(999_999_499), "999.999ms"),
            (Duration::from_nanos(999_999_500), "1.000s"),
            (Duration::from_millis(1_500), "1.500s"),
            (Duration::from_nanos(59_999_499_999), "59.999s"),
            (Duration::from_nanos(59_999_500_000), "1m 0s"),
            (Duration::from_secs(60), "1m 0s"),
            (Duration::from_secs(65), "1m 5s"),
            (Duration::from_millis(65_250), "1m 5.250s"),
        ];
        for (dur, expected) in cases {
            assert_eq!(svg_time(dur), expected, "svg_time({dur:?})");
        }
        assert!(!svg_time(Duration::MAX).is_empty());

        assert_eq!(short_label("foo", 0), "");
        assert_eq!(short_label("foo/", 5), "foo");
        assert_eq!(short_label("a/b/c///", 5), "c");
        assert_eq!(short_label("你好世界", 2), "你…");

        // All illegal XML 1.0 C0 control chars dropped; tab/LF/CR preserved.
        let mut raw = String::new();
        for b in 0x00u8..=0x1f {
            raw.push(b as char);
        }
        raw.push_str("<>&\"'");
        assert_eq!(xml_escape(&raw), "\t\n\r&lt;&gt;&amp;&quot;&apos;");
    }

    #[test]
    fn nice_tick_step_chooses_round_steps() {
        assert_eq!(nice_tick_step(Duration::ZERO, 10), Duration::ZERO);
        assert_eq!(
            nice_tick_step(Duration::from_millis(18), 10),
            Duration::from_millis(2)
        );
        assert_eq!(
            nice_tick_step(Duration::from_millis(100), 10),
            Duration::from_millis(10)
        );
        assert_eq!(
            nice_tick_step(Duration::from_micros(35), 10),
            Duration::from_micros(5)
        );
    }
}
