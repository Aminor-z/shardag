use shardag_exec::*;
use shardag_graph::*;
use shardag_plan::*;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

struct Rendezvous {
    state: Mutex<usize>,
    cv: Condvar,
    n: usize,
}

impl Rendezvous {
    fn new(n: usize) -> Self {
        Rendezvous {
            state: Mutex::new(0),
            cv: Condvar::new(),
            n,
        }
    }

    fn wait(&self) -> bool {
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut count = self.state.lock().unwrap();
        *count += 1;
        self.cv.notify_all();
        while *count < self.n {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, timeout) = self.cv.wait_timeout(count, deadline - now).unwrap();
            count = guard;
            if timeout.timed_out() && *count < self.n {
                return false;
            }
        }
        true
    }
}

#[test]
fn diamond_dependencies_and_outputs() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Ok(output(1u32)));
    let d = b.add("D", |_| Ok(output(10u32)));
    let bb = b.add_with_deps("B", &[a], move |ctx| {
        let v = *ctx.get::<u32>(a)?;
        Ok(output(v + 1))
    });
    let c = b.add_with_deps("C", &[d], move |ctx| {
        let v = *ctx.get::<u32>(d)?;
        Ok(output(v + 2))
    });
    let f = b.add_with_deps("F", &[bb, c], move |ctx| {
        let x = *ctx.get::<u32>(bb)?;
        let y = *ctx.get::<u32>(c)?;
        Ok(output(x + y))
    });
    let dag = b.build().unwrap();
    let runner = DagRunner::new(4).unwrap();
    let report = runner.run(&dag).unwrap();
    assert!(report.get::<u32>(a).is_none());
    assert!(report.get::<u32>(d).is_none());
    assert!(report.get::<u32>(bb).is_none());
    assert!(report.get::<u32>(c).is_none());
    assert_eq!(*report.get::<u32>(f).unwrap(), 14);
    assert_eq!(report.output_count(), 1);
    assert_eq!(report.released_outputs, 4);
    assert_eq!(
        report.completed().collect::<Vec<_>>(),
        [
            TaskId::new(0),
            TaskId::new(1),
            TaskId::new(2),
            TaskId::new(3),
            TaskId::new(4)
        ]
    );
}

#[test]
fn profiled_runner_uses_previous_frame_durations_for_ready_order() {
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let mut builder = DagBuilder::new();
    let fast_order = Arc::clone(&order);
    builder.add("fast", move |_| {
        std::thread::sleep(Duration::from_millis(1));
        fast_order.lock().unwrap().push("fast");
        Ok(output(()))
    });
    let slow_order = Arc::clone(&order);
    builder.add("slow", move |_| {
        std::thread::sleep(Duration::from_millis(10));
        slow_order.lock().unwrap().push("slow");
        Ok(output(()))
    });
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let runner = DagRunner::profiled(1).unwrap();
    let options = RunOptions {
        collect_timings: true,
        ..RunOptions::default()
    };
    runner
        .run_compiled_with(&compiled, options.clone())
        .unwrap();
    let first_run = order.lock().unwrap().clone();
    assert_eq!(first_run, ["fast", "slow"], "no hint yet: FIFO order");
    runner.run_compiled_with(&compiled, options).unwrap();
    let second_run = order.lock().unwrap().clone();
    assert_eq!(
        second_run,
        ["fast", "slow", "slow", "fast"],
        "previous-frame weighted bottom-level moves the slow root first"
    );
}

#[test]
fn serial_runner_matches_parallel_dag_results() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Ok(output(2u32)));
    let d = b.add("D", |_| Ok(output(3u32)));
    let bb = b.add_with_deps("B", &[a], move |ctx| Ok(output(*ctx.get::<u32>(a)? + 1)));
    let c = b.add_with_deps("C", &[d], move |ctx| Ok(output(*ctx.get::<u32>(d)? + 2)));
    let f = b.add_with_deps("F", &[bb, c], move |ctx| {
        Ok(output(*ctx.get::<u32>(bb)? * *ctx.get::<u32>(c)?))
    });
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let runner = DagRunner::profiled(4).unwrap();
    let timed = RunOptions {
        collect_timings: true,
        ..RunOptions::default()
    };
    let parallel = runner.run_compiled_with(&compiled, timed.clone()).unwrap();
    let serial = runner.run_compiled_serial_with(&compiled, timed).unwrap();

    assert_eq!(*serial.get::<u32>(f).unwrap(), 15);
    assert_eq!(serial.output_count(), parallel.output_count());
    assert_eq!(serial.released_outputs, parallel.released_outputs);
    assert_eq!(
        serial.completed().collect::<Vec<_>>(),
        parallel.completed().collect::<Vec<_>>()
    );
    assert_eq!(serial.max_concurrency, 1);
    assert_eq!(serial.timings.len(), compiled.topological_order().len());
}

#[test]
fn independent_roots_run_concurrently() {
    let gate = Arc::new(Rendezvous::new(2));
    let gate_bc = Arc::new(Rendezvous::new(2));
    let mut b = DagBuilder::new();
    let g1 = Arc::clone(&gate);
    let a = b.add("A", move |_| {
        if !g1.wait() {
            return Err(TaskError::new("A did not meet D"));
        }
        Ok(output(1u32))
    });
    let g2 = Arc::clone(&gate);
    let d = b.add("D", move |_| {
        if !g2.wait() {
            return Err(TaskError::new("D did not meet A"));
        }
        Ok(output(2u32))
    });
    let gb = Arc::clone(&gate_bc);
    let b_id = b.add_with_deps("B", &[a], move |ctx| {
        if !gb.wait() {
            return Err(TaskError::new("B did not meet C"));
        }
        Ok(output(*ctx.get::<u32>(a)? + 1))
    });
    let gc = Arc::clone(&gate_bc);
    let c = b.add_with_deps("C", &[d], move |ctx| {
        if !gc.wait() {
            return Err(TaskError::new("C did not meet B"));
        }
        Ok(output(*ctx.get::<u32>(d)? + 1))
    });
    let dag = b.build().unwrap();
    let report = DagRunner::new(2).unwrap().run(&dag).unwrap();
    assert_eq!(*report.get::<u32>(b_id).unwrap(), 2);
    assert_eq!(*report.get::<u32>(c).unwrap(), 3);
    assert!(report.max_concurrency >= 2);
}

#[test]
fn single_worker_still_respects_dependency_order() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Ok(output(7u32)));
    let b_id = b.add_with_deps("B", &[a], move |ctx| Ok(output(*ctx.get::<u32>(a)? * 2)));
    let dag = b.build().unwrap();
    let report = DagRunner::new(1).unwrap().run(&dag).unwrap();
    assert_eq!(*report.get::<u32>(b_id).unwrap(), 14);
    assert_eq!(report.max_concurrency, 1);
}

#[test]
fn cycle_is_rejected() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Ok(output(1u32)));
    let c = b.add("C", |_| Ok(output(2u32)));
    b.add_dependency(a, c);
    b.add_dependency(c, a);
    match b.build() {
        Err(GraphError::Cycle { nodes }) => assert_eq!(nodes.len(), 2),
        other => panic!("expected Cycle, got {other:?}"),
    }
}

#[test]
fn missing_and_duplicate_dependencies_are_rejected() {
    let mut b = DagBuilder::new();
    let _a = b.add("A", |_| Ok(output(1u32)));
    let c = b.add("C", |_| Ok(output(2u32)));
    b.add_dependency(c, TaskId::new(999));
    assert!(matches!(
        b.build(),
        Err(GraphError::MissingDependency {
            task: TaskId(1),
            dependency: TaskId(999)
        })
    ));

    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Ok(output(1u32)));
    b.add_with_deps("B", &[a, a], |_| Ok(output(2u32)));
    assert!(matches!(
        b.build(),
        Err(GraphError::DuplicateDependency {
            task: TaskId(1),
            dependency: TaskId(0)
        })
    ));
}

#[test]
fn failure_skips_dependents_and_reports_failed_task() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Err(TaskError::new("boom")));
    let bb = b.add_with_deps("B", &[a], |_| Ok(output(2u32)));
    let _c = b.add("C", |_| Ok(output(3u32)));
    let dag = b.build().unwrap();
    let err = DagRunner::new(4).unwrap().run(&dag).unwrap_err();
    assert_eq!(err.failed_task(), Some(a));
    match err {
        RunError::TaskFailed { failure, skipped } => {
            assert!(
                skipped.contains(&bb),
                "skipped={skipped:?}, bb={bb}, a={a}, c={_c}, failure={failure:?}"
            );
            assert!(!skipped.contains(&a));
        }
        _ => unreachable!(),
    }
}

#[test]
fn panic_is_reported_as_failure() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| panic!("task panic"));
    let dag = b.build().unwrap();
    let err = DagRunner::new(2).unwrap().run(&dag).unwrap_err();
    assert_eq!(err.failed_task(), Some(a));
    assert!(err.to_string().contains("panicked"));
}

#[test]
fn task_can_read_only_completed_outputs() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Ok(output(5u32)));
    let bb = b.add_with_deps("B", &[a], move |ctx| {
        assert!(ctx.contains(a));
        assert!(ctx.get::<u32>(TaskId::new(999)).is_err());
        Ok(output(*ctx.get::<u32>(a)?))
    });
    let dag = b.build().unwrap();
    let report = DagRunner::new(2).unwrap().run(&dag).unwrap();
    assert_eq!(*report.get::<u32>(bb).unwrap(), 5);
}

#[test]
fn empty_dag_runs() {
    let dag = DagBuilder::new().build().unwrap();
    let report = DagRunner::new(2).unwrap().run(&dag).unwrap();
    assert_eq!(report.output_count(), 0);
    assert_eq!(report.max_concurrency, 0);
}

#[test]
fn same_dag_can_run_twice_with_independent_results() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Ok(output(6u32)));
    let bb = b.add_with_deps("B", &[a], move |ctx| Ok(output(*ctx.get::<u32>(a)? * 2)));
    let dag = b.build().unwrap();
    let runner = DagRunner::new(2).unwrap();
    for _ in 0..2 {
        let report = runner.run(&dag).unwrap();
        assert!(report.get::<u32>(a).is_none());
        assert_eq!(*report.get::<u32>(bb).unwrap(), 12);
        assert_eq!(report.output_count(), 1);
    }
}

#[test]
fn workers_are_reused_across_runs() {
    use std::collections::HashSet;
    use std::thread::ThreadId;

    let seen = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));
    let mut b = DagBuilder::new();
    for _ in 0..32 {
        let seen = Arc::clone(&seen);
        b.add("t", move |_| {
            seen.lock().unwrap().insert(std::thread::current().id());
            Ok(output(1u32))
        });
    }
    let dag = b.build().unwrap();
    let runner = DagRunner::new(4).unwrap();
    for _ in 0..20 {
        runner.run(&dag).unwrap();
    }
    let seen = seen.lock().unwrap();
    assert!(!seen.is_empty());
    assert!(
        seen.len() <= 4,
        "threads exceeded pool size: {}",
        seen.len()
    );
}

#[test]
fn registry_compiles_once_and_runs_repeatedly() {
    let mut reg = DagRegistry::new("");
    let a = reg.register("A", |_| Ok(output(3u32))).unwrap();
    let b = reg
        .register_with_deps("B", &[a], move |ctx| Ok(output(*ctx.get::<u32>(a)? + 1)))
        .unwrap();
    assert_eq!(reg.task_id("A"), Some(a));
    assert!(matches!(
        reg.register("A", |_| Ok(output(0u32))),
        Err(RegistryError::DuplicateName { .. })
    ));
    let compiled = reg.compile().unwrap();
    assert_eq!(
        compiled.levels(),
        &[vec![TaskId::new(0)], vec![TaskId::new(1)]]
    );
    assert_eq!(
        compiled.topological_order(),
        &[TaskId::new(0), TaskId::new(1)]
    );
    let runner = DagRunner::new(2).unwrap();
    for _ in 0..3 {
        let report = runner.run_compiled(&compiled).unwrap();
        assert_eq!(*report.get::<u32>(b).unwrap(), 4);
    }
}

#[test]
fn compiled_levels_expose_parallel_branches() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Ok(output(1u32)));
    let d = b.add("D", |_| Ok(output(2u32)));
    let bb = b.add_with_deps("B", &[a], |_| Ok(output(3u32)));
    let c = b.add_with_deps("C", &[d], |_| Ok(output(4u32)));
    let f = b.add_with_deps("F", &[bb, c], |_| Ok(output(5u32)));
    let compiled = CompiledDag::compile(&b.build().unwrap());
    assert_eq!(compiled.levels(), &[vec![a, d], vec![bb, c], vec![f]]);
    assert_eq!(compiled.dependencies(f), &[bb, c]);
}

#[test]
fn same_resource_is_a_lock_and_prevents_overlap() {
    let mut b = DagBuilder::new();
    for _ in 0..8 {
        b.add_with_resources("oven", &[], &["oven"], |_| Ok(output(1u32)));
    }
    let compiled = CompiledDag::compile(&b.build().unwrap());
    assert_eq!(compiled.resource_names(), &["oven".to_string()]);
    for id in 0..8 {
        assert_eq!(
            compiled.task_resources(TaskId::new(id)),
            &[ResourceId::new(0)]
        );
    }
    let report = DagRunner::new(4).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(report.max_concurrency, 1);
}

#[test]
fn different_resources_can_run_together() {
    let gate = Arc::new(Rendezvous::new(2));
    let mut b = DagBuilder::new();
    let g1 = Arc::clone(&gate);
    let a = b.add_with_resources("A", &[], &["miner"], move |_| {
        if !g1.wait() {
            return Err(TaskError::new("A did not meet D"));
        }
        Ok(output(1u32))
    });
    let g2 = Arc::clone(&gate);
    let d = b.add_with_resources("D", &[], &["field"], move |_| {
        if !g2.wait() {
            return Err(TaskError::new("D did not meet A"));
        }
        Ok(output(2u32))
    });
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    assert!(report.max_concurrency >= 2);
    assert_eq!(*report.get::<u32>(a).unwrap(), 1);
    assert_eq!(*report.get::<u32>(d).unwrap(), 2);
}

#[test]
fn task_can_hold_multiple_resources() {
    let mut b = DagBuilder::new();
    b.add_with_resources("mix", &[], &["a", "b"], |_| Ok(output(1u32)));
    b.add_with_resources("a_only", &[], &["a"], |_| Ok(output(2u32)));
    let compiled = CompiledDag::compile(&b.build().unwrap());
    assert_eq!(compiled.resource_names().len(), 2);
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(report.max_concurrency, 1);
}

#[test]
fn unread_named_outputs_are_dropped_and_consumed_outputs_released() {
    let mut b = DagBuilder::new();
    let a = b.add_with_output_deps("A", &[], &[], |_| {
        Ok(TaskOutputs::new().with("a", 1u32).with("b", 2u32))
    });
    let bb = b.add_with_output_deps("B", &[(a, "a")], &[], move |ctx| {
        assert!(ctx.contains_named(a, "a"));
        assert!(!ctx.contains_named(a, "b"));
        Ok(output(*ctx.get_named::<u32>(a, "a")? + 10))
    });
    let compiled = CompiledDag::compile(&b.build().unwrap());
    assert_eq!(compiled.consumer_count(a, "a"), 1);
    assert_eq!(compiled.consumer_count(a, "b"), 0);
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get::<u32>(bb).unwrap(), 11);
    assert!(!report.contains(a));
    assert!(!report.contains_named(a, "b"));
    assert_eq!(report.released_outputs, 2);
}

#[test]
fn named_output_can_be_taken_by_its_sole_consumer() {
    let mut b = DagBuilder::new();
    let a = b.add_with_output_deps("A", &[], &[], |_| {
        Ok(TaskOutputs::new()
            .with(DEFAULT_OUTPUT, 1u32)
            .with("snapshot", "owned".to_string()))
    });
    let consumer = b.add_with_output_deps("take_snapshot", &[(a, "snapshot")], &[], move |ctx| {
        let snapshot = ctx.take_named::<String>(a, "snapshot")?;
        Ok(output(snapshot))
    });
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(&*report.get::<String>(consumer).unwrap(), "owned");
    assert!(!report.contains_named(a, "snapshot"));
}

#[test]
fn taking_a_named_output_fails_while_another_reader_holds_it() {
    let mut b = DagBuilder::new();
    let a = b.add_with_output_deps("A", &[], &[], |_| {
        Ok(TaskOutputs::new().with("snapshot", "shared".to_string()))
    });
    let consumer = b.add_with_output_deps(
        "read_then_take_snapshot",
        &[(a, "snapshot")],
        &[],
        move |ctx| {
            let held = ctx.get_named::<String>(a, "snapshot")?;
            assert!(ctx.take_named::<String>(a, "snapshot").is_err());
            Ok(output(held.len() as u32))
        },
    );
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get::<u32>(consumer).unwrap(), 6);
}

#[test]
fn taking_multi_consumer_or_retained_output_is_rejected() {
    // Multi-consumer: `c1` attempts `take` before sibling `c2` runs (single worker).
    let mut b = DagBuilder::new();
    let src = b.add("src", |_| Ok(output("shared".to_string())));
    let c1 = b.add_with_deps("c1", &[src], move |ctx| {
        assert!(ctx.take::<String>(src).is_err());
        Ok(output(ctx.get::<String>(src)?.len()))
    });
    let c2 = b.add_with_deps("c2", &[src, c1], move |ctx| {
        Ok(output(ctx.get::<String>(src)?.as_str().to_owned()))
    });
    b.retain_output(c1, DEFAULT_OUTPUT);
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let report = DagRunner::new(1).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get::<usize>(c1).unwrap(), 6);
    assert_eq!(&*report.get::<String>(c2).unwrap(), "shared");

    // Retained sole-consumer: `take` is refused so `RunReport` keeps the output.
    let mut b2 = DagBuilder::new();
    let src2 = b2.add("src", |_| Ok(output("pinned".to_string())));
    let dst2 = b2.add_with_deps("dst", &[src2], move |ctx| {
        assert!(ctx.take::<String>(src2).is_err());
        Ok(output(ctx.get::<String>(src2)?.len()))
    });
    b2.retain_output(src2, DEFAULT_OUTPUT);
    let compiled2 = CompiledDag::compile(&b2.build().unwrap());
    let report2 = DagRunner::new(1).unwrap().run_compiled(&compiled2).unwrap();
    assert_eq!(*report2.get::<usize>(dst2).unwrap(), 6);
    assert_eq!(&*report2.get::<String>(src2).unwrap(), "pinned");
}

#[test]
fn output_is_kept_until_last_consumer_finishes() {
    let mut b = DagBuilder::new();
    let a = b.add_with_output_deps("A", &[], &[], |_| {
        Ok(TaskOutputs::new().with("a", 7u32).with("unused", 9u32))
    });
    let x = b.add_with_output_deps("X", &[(a, "a")], &[], move |ctx| {
        Ok(output(*ctx.get_named::<u32>(a, "a")?))
    });
    let y = b.add_with_output_deps("Y", &[(a, "a")], &[], move |ctx| {
        Ok(output(*ctx.get_named::<u32>(a, "a")? + 1))
    });
    let z = b.add_with_output_deps(
        "Z",
        &[(x, DEFAULT_OUTPUT), (y, DEFAULT_OUTPUT)],
        &[],
        move |ctx| Ok(output(*ctx.get::<u32>(x)? + *ctx.get::<u32>(y)?)),
    );
    let compiled = CompiledDag::compile(&b.build().unwrap());
    assert_eq!(compiled.consumer_count(a, "a"), 2);
    assert_eq!(compiled.consumer_count(a, "unused"), 0);
    let report = DagRunner::new(4).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get::<u32>(z).unwrap(), 15);
    assert!(!report.contains(a));
}

#[test]
fn dropped_outputs_really_drop_their_payloads() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct DropFlag(Arc<AtomicUsize>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let d1 = Arc::clone(&drops);
    let d2 = Arc::clone(&drops);
    let mut b = DagBuilder::new();
    let a = b.add_with_output_deps("A", &[], &[], move |_| {
        Ok(TaskOutputs::new()
            .with("used", DropFlag(Arc::clone(&d1)))
            .with("unused", DropFlag(Arc::clone(&d2))))
    });
    let bb = b.add_with_output_deps("B", &[(a, "used")], &[], move |ctx| {
        let _used = ctx.get_named::<DropFlag>(a, "used")?;
        Ok(output(1u32))
    });
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get::<u32>(bb).unwrap(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn external_consumers_must_retain_named_outputs() {
    let mut b = DagBuilder::new();
    let a = b.add_with_output_deps("A", &[], &[], |_| {
        Ok(TaskOutputs::new().with("a", 1u32).with("b", 2u32))
    });
    b.add_with_output_deps("B", &[(a, "a")], &[], move |ctx| {
        Ok(output(*ctx.get_named::<u32>(a, "a")?))
    });
    b.retain_output(a, "b");
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get_named::<u32>(a, "b").unwrap(), 2);
    assert!(!report.contains_named(a, "a"));
    assert_eq!(report.released_outputs, 1);
}

#[test]
fn registry_can_retain_external_output() {
    let mut reg = DagRegistry::new("");
    let a = reg
        .register("A", |_| {
            Ok(TaskOutputs::new().with("a", 1u32).with("b", 2u32))
        })
        .unwrap();
    reg.register_with_output_deps("B", &[(a, "a")], |_| Ok(output(3u32)))
        .unwrap();
    reg.retain_output(a, "b");
    let compiled = reg.compile().unwrap();
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get_named::<u32>(a, "b").unwrap(), 2);
}

#[test]
fn resources_form_a_full_dag_without_manual_edges() {
    let mut b = DagBuilder::new();
    let a = b.add_resource_task("A", &[], &["ore"], &[], |_| {
        Ok(TaskOutputs::new().with("ore", 10u32))
    });
    let bb = b.add_resource_task("B", &["ore"], &["metal"], &[], move |ctx| {
        Ok(TaskOutputs::new().with("metal", *ctx.get_named::<u32>(a, "ore")? * 2))
    });
    let d = b.add_resource_task("D", &[], &["food"], &[], |_| {
        Ok(TaskOutputs::new().with("food", 7u32))
    });
    let c = b.add_resource_task("C", &["food"], &["meal"], &[], move |ctx| {
        Ok(TaskOutputs::new().with("meal", *ctx.get_named::<u32>(d, "food")? + 3))
    });
    let compiled = CompiledDag::compile(&b.build().unwrap());
    assert_eq!(compiled.dependencies(bb), &[a]);
    assert_eq!(compiled.dependencies(c), &[d]);
    assert_eq!(compiled.declared_outputs(a), &["ore".to_string()]);
    let report = DagRunner::new(4).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get_named::<u32>(bb, "metal").unwrap(), 20);
    assert_eq!(*report.get_named::<u32>(c, "meal").unwrap(), 10);
}

#[test]
fn missing_and_duplicate_resource_producers_are_rejected() {
    let mut b = DagBuilder::new();
    b.add_resource_task("B", &["missing"], &[], &[], |_| Ok(output(1u32)));
    assert!(matches!(
        b.build(),
        Err(GraphError::MissingProducer { task: TaskId(0), resource }) if resource == "missing"
    ));

    let mut b = DagBuilder::new();
    b.add_resource_task("A", &[], &["ore"], &[], |_| Ok(output(1u32)));
    b.add_resource_task("B", &[], &["ore"], &[], |_| Ok(output(2u32)));
    assert!(matches!(
        b.build(),
        Err(GraphError::DuplicateProducer { resource, .. }) if resource == "ore"
    ));
}

#[test]
fn external_resource_input_is_allowed() {
    let mut b = DagBuilder::new();
    b.declare_external_resource("world.time");
    let a = b.add_resource_task("A", &["world.time"], &[], &[], |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&b.build().unwrap());
    assert!(compiled.dependencies(a).is_empty());
    assert_eq!(
        *DagRunner::new(1)
            .unwrap()
            .run_compiled(&compiled)
            .unwrap()
            .get::<u32>(a)
            .unwrap(),
        1
    );
}

#[test]
fn declared_output_must_be_produced() {
    let mut b = DagBuilder::new();
    b.add_resource_task("A", &[], &["ore"], &[], |_| {
        Ok(TaskOutputs::new().with("not_ore", 1u32))
    });
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let err = DagRunner::new(1)
        .unwrap()
        .run_compiled(&compiled)
        .unwrap_err();
    assert!(
        err.to_string().contains("declared output resource"),
        "unexpected error: {err}"
    );
}

#[test]
fn retained_resource_output_is_readable_outside_dag() {
    let mut b = DagBuilder::new();
    let a = b.add_resource_task("A", &[], &["ore", "slag"], &[], |_| {
        Ok(TaskOutputs::new().with("ore", 1u32).with("slag", 2u32))
    });
    b.add_resource_task("B", &["ore"], &[], &[], move |ctx| {
        Ok(output(*ctx.get_named::<u32>(a, "ore")?))
    });
    b.retain_output(a, "slag");
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get_named::<u32>(a, "slag").unwrap(), 2);
    assert!(!report.contains_named(a, "ore"));
}

#[test]
fn output_id_is_the_hot_path_and_name_is_debug_only() {
    let mut reg = DagRegistry::new("");
    let a = reg
        .register_id_task("A", &[], &["ore", "slag"], &[], |h| {
            let ore = h.output(0).id();
            let slag = h.output(1).id();
            move |_ctx| Ok(TaskOutputs::new().with_id(ore, 10u32).with_id(slag, 2u32))
        })
        .unwrap();
    let ore = a.output(0);
    let b = reg
        .register_id_task("B", &[ore], &["metal"], &[], |h| {
            let input = ore.id();
            let metal = h.output(0).id();
            move |ctx| {
                let ore = *ctx.get_id::<u32>(input)?;
                Ok(TaskOutputs::new().with_id(metal, ore * 2))
            }
        })
        .unwrap();
    let compiled = reg.compile().unwrap();
    assert_eq!(compiled.consumer_count_id(ore.id()), 1);
    assert_eq!(compiled.output_name(ore.id()), Some("A.ore"));
    let report = DagRunner::new(2).unwrap().run_compiled(&compiled).unwrap();
    let metal = b.output(0);
    assert_eq!(*report.get_id::<u32>(metal.id()).unwrap(), 20);
    assert!(!report.contains_named(a.task, "slag"));
}

#[test]
fn id_output_can_be_retained_for_external_read() {
    let mut reg = DagRegistry::new("");
    let a = reg
        .register_id_task("A", &[], &["ore", "slag"], &[], |h| {
            let ore = h.output(0).id();
            let slag = h.output(1).id();
            move |_ctx| Ok(TaskOutputs::new().with_id(ore, 1u32).with_id(slag, 2u32))
        })
        .unwrap();
    let slag = a.output(1);
    reg.retain_id_output(slag);
    let compiled = reg.compile().unwrap();
    let report = DagRunner::new(1).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(*report.get_id::<u32>(slag.id()).unwrap(), 2);
    assert_eq!(compiled.output_name(slag.id()), Some("A.slag"));
}
