use std::time::Duration;

use shardag_exec::{DagRunner, DagRunnerMode, RunOptions};
use shardag_graph::{DagBuilder, output};
use shardag_plan::CompiledDag;
use shardag_viz::DagProfile;

#[test]
fn profile_aggregates_runs_waits_and_critical_path() {
    let mut builder = DagBuilder::new();
    let a = builder.add("A", |_| {
        std::thread::sleep(Duration::from_millis(2));
        Ok(output(1u32))
    });
    let b = builder.add("B", |_| {
        std::thread::sleep(Duration::from_millis(2));
        Ok(output(2u32))
    });
    let c = builder.add_with_deps("C", &[a, b], move |ctx| {
        Ok(output(*ctx.get::<u32>(a)? + *ctx.get::<u32>(b)?))
    });
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let runner = DagRunner::profiled(2).unwrap();
    assert_eq!(runner.mode(), DagRunnerMode::Profiled);
    let options = RunOptions {
        collect_timings: true,
        ..RunOptions::default()
    };
    let mut profile = DagProfile::new(&compiled, 8);

    for _ in 0..5 {
        let report = runner
            .run_compiled_with(&compiled, options.clone())
            .expect("run");
        assert_eq!(report.timings.len(), 3);
        let c_timing = report
            .timings
            .iter()
            .find(|timing| timing.id == c)
            .expect("C timing");
        assert!(
            c_timing.wait <= c_timing.started_at,
            "wait must not exceed relative start time"
        );
        assert!(
            report.critical_path.contains(&c)
                && (report.critical_path.contains(&a) || report.critical_path.contains(&b)),
            "critical path should contain one dependency branch and the join node"
        );
        profile.record(&report);
    }

    assert_eq!(profile.runs(), 5);
    let snapshot = profile.snapshot();
    assert_eq!(snapshot.runs, 5);
    assert_eq!(snapshot.nodes.len(), 3);
    let by_name = |name: &str| {
        snapshot
            .nodes
            .iter()
            .find(|node| node.name == name)
            .expect(name)
    };
    for name in ["A", "B"] {
        let node = by_name(name);
        assert_eq!(node.runs, 5);
        assert!(node.total >= Duration::from_millis(10));
        assert!(node.max >= Duration::from_millis(2));
        assert!(node.p50 <= node.p99);
        assert!(by_name(name).min.unwrap() > Duration::ZERO);
    }
    let c_node = by_name("C");
    assert_eq!(c_node.runs, 5);
    assert_eq!(c_node.critical_hits, 5);
    assert!(c_node.total < Duration::from_millis(10));
    assert!(c_node.p50 <= c_node.p99);
    assert!(by_name("A").critical_hits + by_name("B").critical_hits >= 5);
}

#[test]
fn profile_without_timings_does_not_invent_runs() {
    let mut builder = DagBuilder::new();
    let a = builder.add("A", |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let runner = DagRunner::new(1).unwrap();
    assert_eq!(runner.mode(), DagRunnerMode::Fast);
    let report = runner
        .run_compiled_with(
            &compiled,
            RunOptions {
                collect_timings: true,
                ..RunOptions::default()
            },
        )
        .expect("run");
    assert!(report.timings.is_empty());
    assert!(report.critical_path.is_empty());

    let mut profile = DagProfile::new(&compiled, 4);
    profile.record(&report);
    let snapshot = profile.snapshot();
    assert_eq!(snapshot.runs, 1);
    assert_eq!(snapshot.nodes[0].runs, 0);
    assert_eq!(snapshot.nodes[0].total, Duration::ZERO);
    assert_eq!(profile.task_id("A"), Some(a));
}

#[test]
fn profile_aggregates_named_shard_groups() {
    let mut builder = DagBuilder::new();
    let first = builder.add("G.0", |_| {
        std::thread::sleep(Duration::from_millis(1));
        Ok(output(1u32))
    });
    let second = builder.add("G.1", |_| {
        std::thread::sleep(Duration::from_millis(1));
        Ok(output(2u32))
    });
    builder.add_with_deps("G", &[first, second], |_| Ok(output(3u32)));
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
    let mut profile = DagProfile::new(&compiled, 4);
    profile.record(&report);
    let snapshot = profile.snapshot();
    let group = snapshot.group("G").expect("group");
    assert_eq!(group.tasks, 3);
    assert_eq!(group.runs, 3);
    assert!(group.total >= Duration::from_millis(2));
    assert!(group.mean() > Duration::ZERO);
    assert!(snapshot.group("missing").is_none());
}

#[test]
fn profile_reset_clears_stats_and_percentiles_remain_exact() {
    let mut builder = DagBuilder::new();
    builder.add("A", |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let runner = DagRunner::profiled(1).unwrap();
    let options = RunOptions {
        collect_timings: true,
        ..RunOptions::default()
    };
    let mut profile = DagProfile::new(&compiled, 16);
    for _ in 0..5 {
        let report = runner
            .run_compiled_with(&compiled, options.clone())
            .unwrap();
        profile.record(&report);
    }
    let snap = profile.snapshot();
    assert_eq!(snap.nodes[0].runs, 5);
    assert!(snap.nodes[0].p50 <= snap.nodes[0].p99);
    assert!(snap.nodes[0].p99 <= snap.nodes[0].max);

    profile.reset();
    assert_eq!(profile.runs(), 0);
    let empty = profile.snapshot();
    assert_eq!(empty.nodes[0].runs, 0);
    assert_eq!(empty.nodes[0].p50, Duration::ZERO);
    assert_eq!(empty.nodes[0].p99, Duration::ZERO);
}

#[test]
fn zero_sample_capacity_disables_sampling_and_percentiles_use_rounded_index() {
    let mut builder = DagBuilder::new();
    builder.add("A", |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&builder.build().unwrap());

    // 1. capacity == 0 retains no samples while still aggregating runs/total/min/max.
    let mut no_samples = DagProfile::new(&compiled, 0);
    assert_eq!(no_samples.sample_capacity(), 0);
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
    no_samples.record(&report);
    let snap0 = no_samples.snapshot();
    assert_eq!(snap0.nodes[0].runs, 1);
    assert_eq!(snap0.nodes[0].p50, Duration::ZERO);
    assert_eq!(snap0.nodes[0].p99, Duration::ZERO);
    assert!(snap0.nodes[0].min.is_some());

    // 2. Rounded-index `round((len - 1) * p)` on 4 sorted samples [1, 2, 3, 4]:
    //    p50 idx = ((3 * 0.50).round()) = 2 -> 3ms (floor would give 2ms).
    let mut prof = DagProfile::new(&compiled, 4);
    let mut r = report;
    for ms in [1, 2, 3, 4] {
        r.timings[0].duration = Duration::from_millis(ms);
        prof.record(&r);
    }
    let snap = prof.snapshot();
    assert_eq!(snap.nodes[0].p50, Duration::from_millis(3));
    assert_eq!(snap.nodes[0].p99, Duration::from_millis(4));

    // 3. DagParallelProfile::new(0) disables sample retention while preserving exact max_concurrency.
    let mut par_no_samples = shardag_viz::parallel::DagParallelProfile::new(0);
    assert_eq!(par_no_samples.sample_capacity(), 0);
    assert!(par_no_samples.record(&r, 1).is_some());
    let par_snap = par_no_samples.snapshot();
    assert_eq!(par_snap.runs, 1);
    assert_eq!(par_snap.p50_worker_utilization, 0.0);
    assert_eq!(par_snap.p99_worker_utilization, 0.0);
    assert_eq!(par_snap.max_concurrency, 1);

    // 4. Peak max_concurrency persists even after earlier samples are evicted.
    let mut par_win = shardag_viz::parallel::DagParallelProfile::new(1);
    let mut hi = shardag_viz::parallel::DagParallelStats::from_report(&r, 4).unwrap();
    hi.max_concurrency = 4;
    let mut lo = hi.clone();
    lo.max_concurrency = 1;
    par_win.record_stats(&hi);
    par_win.record_stats(&lo);
    assert_eq!(par_win.snapshot().max_concurrency, 4);

    // 5. Hand-constructed stats with workers == 0 are normalized to workers >= 1,
    //    drop out-of-range worker entries from total_cpu_busy, and exercise reset_for_workers(1).
    let mut zero_w = hi.clone();
    zero_w.workers = 0;
    zero_w.elapsed = Duration::from_millis(10);
    zero_w.per_worker[0].busy = Duration::from_millis(4);
    zero_w.per_worker[1].busy = Duration::from_millis(5);
    let mut par_zw = shardag_viz::parallel::DagParallelProfile::new(0);
    par_zw.record_stats(&hi); // workers == 4
    par_zw.record_stats(&zero_w); // resets down to workers == 1
    let zw_snap = par_zw.snapshot();
    assert_eq!(zw_snap.workers, 1);
    assert_eq!(zw_snap.per_worker.len(), 1);
    assert_eq!(zw_snap.max_concurrency, 4);
    assert_eq!(
        zw_snap.worker_utilization,
        zw_snap.per_worker[0].utilization
    );
}
