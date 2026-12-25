//! Exhaustive 4-node DAG topology and policy cross-matrix tests comparing
//! `Fast(1/2/4)` and `Profiled(2)` (with `OrderShim`) against `Serial`.

use shardag_exec::{DagRunner, DagRunnerMode, FailurePolicy, OrderShim, RunError, RunOptions};
use shardag_graph::{DEFAULT_OUTPUT, DagBuilder, TaskId, TaskOutputs, TaskResult, output};
use shardag_plan::CompiledDag;

/// All 6 directed edges `(u, v)` with `u < v` on 4 nodes -> `2^6 = 64` DAGs.
const EDGES_4: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

#[derive(Clone, Copy, Debug)]
enum NodeBehavior {
    Normal,
    Prune,
    Fail,
    SkipDefault,
}

fn build_4node_dag(
    mask: u8,
    behaviors: [NodeBehavior; 4],
    lock_mask: u8,
    retain_all: bool,
) -> (CompiledDag, Vec<TaskId>) {
    let mut b = DagBuilder::new();
    let mut ids: Vec<TaskId> = Vec::with_capacity(4);
    for (node, &behavior) in behaviors.iter().enumerate() {
        let deps: Vec<TaskId> = EDGES_4
            .iter()
            .enumerate()
            .filter(|&(bit, &(_, dst))| dst == node && (mask & (1 << bit)) != 0)
            .map(|(_, &(src, _))| ids[src])
            .collect();
        let locks: &[&str] = if (lock_mask & (1 << node)) != 0 {
            &["shared"]
        } else {
            &[]
        };
        let id = match behavior {
            NodeBehavior::Normal => {
                let deps_cb = deps.clone();
                b.add_with_resources(&format!("n{node}"), &deps, locks, move |ctx| {
                    let mut acc = 10u64.pow(node as u32);
                    for &d in &deps_cb {
                        acc = acc.wrapping_add(*ctx.get::<u64>(d)?);
                    }
                    Ok(output(acc))
                })
            }
            NodeBehavior::Prune => {
                let deps_cb = deps.clone();
                b.add_prunable_full(&format!("n{node}"), &deps, locks, move |ctx| {
                    for &d in &deps_cb {
                        if ctx.get::<u64>(d).is_err() {
                            return TaskResult::failed("missing dep in prune node");
                        }
                    }
                    TaskResult::prune("matrix_prune")
                })
            }
            NodeBehavior::Fail => b.add_with_resources(&format!("n{node}"), &deps, locks, |_| {
                Err(shardag_graph::TaskError::new("matrix_fail").with_code("m_fail"))
            }),
            NodeBehavior::SkipDefault => {
                let val = 700 + node as u64;
                b.add_with_skip(
                    &format!("n{node}"),
                    &deps,
                    |_| Err(shardag_graph::TaskError::new("should have skipped")),
                    |_| true,
                    move || output(val),
                )
            }
        };
        if retain_all {
            b.retain_output(id, DEFAULT_OUTPUT);
        }
        ids.push(id);
    }
    (CompiledDag::compile(&b.build().expect("acyclic DAG")), ids)
}

#[test]
fn exhaustive_64_four_node_dags_match_serial_across_modes_and_policies() {
    let runners = [
        ("fast1", DagRunner::fast(1).unwrap()),
        ("fast2", DagRunner::fast(2).unwrap()),
        ("fast4", DagRunner::fast(4).unwrap()),
        (
            "prof2",
            DagRunner::with_mode(2, DagRunnerMode::Profiled).unwrap(),
        ),
    ];
    let serial = DagRunner::fast(1).unwrap();

    for mask in 0u8..64 {
        let behaviors = [
            NodeBehavior::Normal,
            NodeBehavior::Normal,
            NodeBehavior::Normal,
            NodeBehavior::Normal,
        ];
        let (compiled, ids) = build_4node_dag(mask, behaviors, mask & 0b1010, true);
        let expected = serial.run_compiled(&compiled).expect("serial ok");
        let expected_vals: Vec<u64> = ids
            .iter()
            .map(|&id| *expected.get::<u64>(id).expect("retained"))
            .collect();

        for (label, runner) in &runners {
            let opts = RunOptions {
                collect_timings: *label == "prof2",
                collect_worker_trace: *label == "prof2",
                failure_policy: FailurePolicy::AbortRun,
                env: None,
                order_shim: Some(OrderShim {
                    seed: (mask as u64).wrapping_mul(0x9e37_79b9) ^ 0x55aa,
                    delay_mask: 0x3,
                }),
                admission_priority: 0,
                resource_demand: Default::default(),
            };
            let report = runner
                .run_compiled_with(&compiled, opts)
                .expect("parallel ok");
            let actual_vals: Vec<u64> = ids
                .iter()
                .map(|&id| *report.get::<u64>(id).expect("retained"))
                .collect();
            assert_eq!(actual_vals, expected_vals, "mask={mask} runner={label}");
        }
    }
}

#[test]
fn failure_prune_and_skip_matrix_matches_serial_under_abort_and_branch_skip() {
    let runner_fast = DagRunner::fast(4).unwrap();
    let runner_serial = DagRunner::fast(1).unwrap();

    let behavior_sets = [
        [
            NodeBehavior::Prune,
            NodeBehavior::Normal,
            NodeBehavior::Normal,
            NodeBehavior::Normal,
        ],
        [
            NodeBehavior::Normal,
            NodeBehavior::Prune,
            NodeBehavior::Normal,
            NodeBehavior::Normal,
        ],
        [
            NodeBehavior::Normal,
            NodeBehavior::Fail,
            NodeBehavior::Normal,
            NodeBehavior::Normal,
        ],
        [
            NodeBehavior::Fail,
            NodeBehavior::Normal,
            NodeBehavior::SkipDefault,
            NodeBehavior::Normal,
        ],
        [
            NodeBehavior::SkipDefault,
            NodeBehavior::Fail,
            NodeBehavior::Prune,
            NodeBehavior::Normal,
        ],
    ];

    for (bi, behaviors) in behavior_sets.into_iter().enumerate() {
        for mask in (0u8..64).step_by(3) {
            let (compiled, ids) = build_4node_dag(mask, behaviors, 0, true);
            for policy in [FailurePolicy::AbortRun, FailurePolicy::BranchSkip] {
                let opts = RunOptions {
                    failure_policy: policy,
                    order_shim: Some(OrderShim {
                        seed: ((bi as u64) << 16) ^ mask as u64,
                        delay_mask: 0x1,
                    }),
                    ..RunOptions::default()
                };
                let s_res = runner_serial.run_compiled_serial_with(&compiled, opts.clone());
                let p_res = runner_fast.run_compiled_with(&compiled, opts);

                match (s_res, p_res) {
                    (Ok(sr), Ok(pr)) => {
                        let s_vals: Vec<Option<u64>> = ids
                            .iter()
                            .map(|&id| sr.get::<u64>(id).map(|v| *v))
                            .collect();
                        let p_vals: Vec<Option<u64>> = ids
                            .iter()
                            .map(|&id| pr.get::<u64>(id).map(|v| *v))
                            .collect();
                        assert_eq!(p_vals, s_vals, "bi={bi} mask={mask} policy={policy:?}");
                        let mut s_done: Vec<_> = sr.completed_tasks().to_vec();
                        let mut p_done: Vec<_> = pr.completed_tasks().to_vec();
                        s_done.sort_unstable();
                        p_done.sort_unstable();
                        assert_eq!(p_done, s_done, "completed mismatch bi={bi} mask={mask}");
                        assert_eq!(
                            pr.pruned().len(),
                            sr.pruned().len(),
                            "pruned len mismatch bi={bi} mask={mask}"
                        );
                        assert_eq!(
                            pr.failures().len(),
                            sr.failures().len(),
                            "failures len mismatch bi={bi} mask={mask}"
                        );
                    }
                    (
                        Err(RunError::TaskFailed { failure: sf, .. }),
                        Err(RunError::TaskFailed { failure: pf, .. }),
                    ) => {
                        assert_eq!(
                            pf.code(),
                            sf.code(),
                            "bi={bi} mask={mask} policy={policy:?}"
                        );
                    }
                    (s, p) => {
                        panic!(
                            "outcome mismatch bi={bi} mask={mask} policy={policy:?}: serial={s:?} parallel={p:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn named_output_take_safety_matrix_across_fanout() {
    // 1 consumer, non-retained => take succeeds; 2 consumers => take refused and sibling reads ok.
    let runner = DagRunner::fast(2).unwrap();
    for fanout in [1usize, 2, 3] {
        for retained in [false, true] {
            let mut b = DagBuilder::new();
            let src = b.add("src", |_| {
                Ok(TaskOutputs::new().with("buf", "payload".to_string()))
            });
            let mut consumers = Vec::new();
            for i in 0..fanout {
                let id =
                    b.add_with_output_deps(&format!("c{i}"), &[(src, "buf")], &[], move |ctx| {
                        let expect_take = fanout == 1 && !retained;
                        let val = if expect_take {
                            ctx.take_named::<String>(src, "buf")?
                        } else {
                            assert!(
                                ctx.take_named::<String>(src, "buf").is_err(),
                                "fanout={fanout} retained={retained} must refuse take"
                            );
                            ctx.get_named::<String>(src, "buf")?.as_str().to_owned()
                        };
                        Ok(output(val.len() + i))
                    });
                b.retain_output(id, DEFAULT_OUTPUT);
                consumers.push(id);
            }
            if retained {
                b.retain_output(src, "buf");
            }
            let compiled = CompiledDag::compile(&b.build().unwrap());
            let report = runner.run_compiled(&compiled).expect("run ok");
            for (i, &cid) in consumers.iter().enumerate() {
                assert_eq!(*report.get::<usize>(cid).unwrap(), 7 + i);
            }
            if retained {
                assert_eq!(&*report.get_named::<String>(src, "buf").unwrap(), "payload");
            } else {
                assert!(!report.contains_named(src, "buf"));
            }
        }
    }
}
