//! `SkipPolicy`: evaluated after dependencies finish and before task execution.

use shardag_exec::*;
use shardag_graph::*;
use shardag_plan::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn skipped_node_never_runs_and_default_output_feeds_downstream() {
    let mut reg = DagRegistry::new("");
    let executed = Arc::new(AtomicUsize::new(0));

    let a = reg.register("A", |_| Ok(output(1u32))).unwrap();
    let count = Arc::clone(&executed);
    let b = reg
        .register_with_skip(
            "B",
            &[a],
            move |_| {
                count.fetch_add(1, Ordering::SeqCst);
                Ok(output(100u32))
            },
            |_| true,
            || output(7u32),
        )
        .unwrap();
    let c = reg
        .register_with_skip(
            "C",
            &[b],
            move |ctx| Ok(output(*ctx.get::<u32>(b)? + 1)),
            |_| false,
            || output(0u32),
        )
        .unwrap();

    let compiled = reg.compile().unwrap();
    let options = RunOptions {
        collect_timings: true,
        ..RunOptions::default()
    };
    let runner = DagRunner::profiled(4).unwrap();
    let report = runner
        .run_compiled_with(&compiled, options.clone())
        .unwrap();

    assert_eq!(executed.load(Ordering::SeqCst), 0);
    assert_eq!(report.skipped_nodes(), &[b]);
    assert_eq!(*report.get::<u32>(c).unwrap(), 8);
    assert!(!report.timings.iter().any(|timing| timing.id == b));
    assert!(report.completed().any(|id| id == b));

    let serial = runner.run_compiled_serial_with(&compiled, options).unwrap();
    assert_eq!(serial.skipped_nodes(), &[b]);
    assert_eq!(*serial.get::<u32>(c).unwrap(), 8);
    assert_eq!(executed.load(Ordering::SeqCst), 0);
}

#[test]
fn skip_is_decided_only_after_dependencies() {
    let mut reg = DagRegistry::new("");
    let produced = Arc::new(AtomicUsize::new(0));
    let observed = Arc::new(AtomicUsize::new(u32::MAX as usize));

    let upstream = Arc::clone(&produced);
    let a = reg
        .register("A", move |_| {
            upstream.fetch_add(1, Ordering::SeqCst);
            Ok(output(5u32))
        })
        .unwrap();
    let seen = Arc::clone(&observed);
    let body = Arc::new(AtomicUsize::new(0));
    let body_task = Arc::clone(&body);
    let b = reg
        .register_with_skip(
            "B",
            &[a],
            move |_| {
                body_task.fetch_add(1, Ordering::SeqCst);
                Ok(output(99u32))
            },
            move |ctx| {
                let value = ctx.get::<u32>(a).map(|value| *value).unwrap_or(0);
                seen.store(value as usize, Ordering::SeqCst);
                value == 5
            },
            || output(42u32),
        )
        .unwrap();

    let report = DagRunner::new(2)
        .unwrap()
        .run_compiled(&reg.compile().unwrap())
        .unwrap();

    assert_eq!(produced.load(Ordering::SeqCst), 1);
    assert_eq!(observed.load(Ordering::SeqCst), 5);
    assert_eq!(body.load(Ordering::SeqCst), 0);
    assert_eq!(report.skipped_nodes(), &[b]);
}

#[test]
fn skip_false_runs_normally() {
    let mut reg = DagRegistry::new("");
    let executed = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&executed);
    let a = reg
        .register_with_skip(
            "A",
            &[],
            move |_| {
                count.fetch_add(1, Ordering::SeqCst);
                Ok(output(3u32))
            },
            |_| false,
            || output(77u32),
        )
        .unwrap();

    let report = DagRunner::new(2)
        .unwrap()
        .run_compiled(&reg.compile().unwrap())
        .unwrap();
    assert_eq!(executed.load(Ordering::SeqCst), 1);
    assert!(report.skipped_nodes().is_empty());
    assert_eq!(*report.get::<u32>(a).unwrap(), 3);
}

#[test]
fn id_task_path_supports_skip() {
    let mut reg = DagRegistry::new("");
    let executed = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&executed);
    reg.register_id_task_with_skip(
        "A",
        &[],
        &[],
        &[],
        move |_registration| {
            move |_| {
                count.fetch_add(1, Ordering::SeqCst);
                Ok(TaskOutputs::new())
            }
        },
        |_| true,
        TaskOutputs::new,
    )
    .unwrap();

    let report = DagRunner::new(2)
        .unwrap()
        .run_compiled(&reg.compile().unwrap())
        .unwrap();
    assert_eq!(executed.load(Ordering::SeqCst), 0);
    assert_eq!(report.skipped_node_count(), 1);
}

#[test]
fn skip_not_evaluated_when_dependency_failed() {
    let mut reg = DagRegistry::new("");
    let predicate_calls = Arc::new(AtomicUsize::new(0));
    let body_calls = Arc::new(AtomicUsize::new(0));

    let a = reg.register("A", |_| Err(TaskError::new("boom"))).unwrap();
    let predicate = Arc::clone(&predicate_calls);
    let body = Arc::clone(&body_calls);
    let b = reg
        .register_with_skip(
            "B",
            &[a],
            move |_| {
                body.fetch_add(1, Ordering::SeqCst);
                Ok(output(1u32))
            },
            move |_| {
                predicate.fetch_add(1, Ordering::SeqCst);
                true
            },
            || output(9u32),
        )
        .unwrap();

    let report = DagRunner::new(2)
        .unwrap()
        .run_compiled_with(&reg.compile().unwrap(), RunOptions::branch_skip())
        .unwrap();

    assert_eq!(predicate_calls.load(Ordering::SeqCst), 0);
    assert_eq!(body_calls.load(Ordering::SeqCst), 0);
    assert!(report.skipped_nodes().is_empty());
    assert_eq!(report.skipped()[0].id, b);
    assert_eq!(report.skipped()[0].reason, SkipReason::Failed { task: a });
    assert!(!report.contains(b));
}

#[test]
fn skip_not_evaluated_after_abort() {
    let mut reg = DagRegistry::new("");
    let predicate_calls = Arc::new(AtomicUsize::new(0));
    let a = reg.register("A", |_| Err(TaskError::new("boom"))).unwrap();
    let predicate = Arc::clone(&predicate_calls);
    reg.register_with_skip(
        "B",
        &[a],
        |_| Ok(output(1u32)),
        move |_| {
            predicate.fetch_add(1, Ordering::SeqCst);
            true
        },
        || output(9u32),
    )
    .unwrap();

    let result = DagRunner::new(2)
        .unwrap()
        .run_compiled(&reg.compile().unwrap());
    assert!(matches!(result, Err(RunError::TaskFailed { .. })));
    assert_eq!(predicate_calls.load(Ordering::SeqCst), 0);
}
