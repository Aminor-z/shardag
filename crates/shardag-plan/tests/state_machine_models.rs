//! Pure-`std` deterministic state-machine model test for `DynamicGraphs`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use shardag_graph::{DagBuilder, output};
use shardag_plan::{CompiledDag, DynamicError, DynamicGraphs, GraphHandle, GraphKey};

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

#[test]
fn dynamic_graphs_matches_reference_model_across_seeded_sequences() {
    let mut b1 = DagBuilder::new();
    b1.add("a", |_| Ok(output(1u32)));
    let dag_a = Arc::new(CompiledDag::compile(&b1.build().unwrap()));

    let mut b2 = DagBuilder::new();
    b2.add("b", |_| Ok(output(2u32)));
    let dag_b = Arc::new(CompiledDag::compile(&b2.build().unwrap()));

    let keys = ["g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7"];

    for &(seed, max_graphs, quota) in &[
        (0x1357_9bdf_2468_ace0, 4usize, 1usize),
        (0xfeed_face_dead_c0de, 6usize, 2usize),
        (0x4242_4242_1234_5678, 3usize, 1usize),
        (0xaaaa_5555_0000_ffff, 8usize, 3usize),
    ] {
        let mut rng = Rng(seed);
        let mut dg = DynamicGraphs::new(max_graphs, quota).expect("valid limits");

        let mut ref_step = 0u64;
        let mut ref_at_boundary = true;
        let mut ref_budget_step: Option<u64> = None;
        let mut ref_budget_rem = quota;
        let mut ref_live: HashMap<String, (GraphHandle, Arc<CompiledDag>)> = HashMap::new();
        let mut ref_pending: BTreeMap<(u64, String), Arc<CompiledDag>> = BTreeMap::new();
        let mut ref_pending_keys: HashMap<String, u64> = HashMap::new();
        let mut ref_deferred_counted: BTreeSet<(u64, String)> = BTreeSet::new();
        let mut ref_deferred_checked_step: Option<u64> = None;
        let mut ref_deferred = 0usize;
        let mut stale_handles: Vec<GraphHandle> = Vec::new();

        for _ in 0..800 {
            match rng.range(10) {
                // begin_step (monotonic or same step)
                0 => {
                    let next = ref_step + rng.range(3) as u64;
                    dg.begin_step(next);
                    if next > ref_step {
                        ref_deferred_counted.clear();
                        ref_deferred_checked_step = None;
                    }
                    ref_step = next;
                    ref_at_boundary = true;
                }
                // end_boundary
                1 => {
                    dg.end_boundary();
                    ref_at_boundary = false;
                }
                // register
                2..=4 => {
                    let key_str = keys[rng.range(keys.len())].to_string();
                    let key = GraphKey::new(&key_str);
                    let compiled = if rng.range(2) == 0 {
                        Arc::clone(&dag_a)
                    } else {
                        Arc::clone(&dag_b)
                    };
                    let act_step = ref_step
                        .saturating_add(rng.range(4) as u64)
                        .saturating_sub(1);
                    let res = dg.register(key.clone(), Arc::clone(&compiled), act_step);
                    if !ref_at_boundary {
                        assert_eq!(res, Err(DynamicError::NotAtStepBoundary));
                    } else if let Some((h, existing)) = ref_live.get(&key_str) {
                        if Arc::ptr_eq(existing, &compiled) {
                            assert_eq!(res, Ok(Some(*h)));
                        } else {
                            assert_eq!(res, Err(DynamicError::KeyConflict { key }));
                        }
                    } else if ref_pending_keys.contains_key(&key_str) {
                        assert_eq!(res, Err(DynamicError::KeyConflict { key }));
                    } else if ref_live.len() + ref_pending.len() >= max_graphs {
                        assert_eq!(
                            res,
                            Err(DynamicError::GraphLimitReached { limit: max_graphs })
                        );
                    } else {
                        assert_eq!(res, Ok(None));
                        ref_pending_keys.insert(key_str.clone(), act_step);
                        if ref_deferred_checked_step == Some(ref_step)
                            && act_step <= ref_step
                            && ref_deferred_counted.insert((act_step, key_str.clone()))
                        {
                            ref_deferred += 1;
                        }
                        ref_pending.insert((act_step, key_str), compiled);
                    }
                }
                // try_activate_due / activate_due
                5..=7 => {
                    let res = if rng.range(2) == 0 {
                        dg.try_activate_due()
                    } else if ref_at_boundary {
                        Ok(dg.activate_due())
                    } else {
                        Err(DynamicError::NotAtStepBoundary)
                    };
                    if !ref_at_boundary {
                        assert_eq!(res, Err(DynamicError::NotAtStepBoundary));
                    } else {
                        let activated = res.expect("activate ok");
                        if ref_budget_step != Some(ref_step) {
                            ref_budget_step = Some(ref_step);
                            ref_budget_rem = quota;
                        }
                        let mut expected_keys = Vec::new();
                        while let Some(first) = ref_pending.first_entry() {
                            if first.key().0 > ref_step {
                                break;
                            }
                            if ref_budget_rem == 0 {
                                if ref_deferred_checked_step != Some(ref_step) {
                                    ref_deferred_checked_step = Some(ref_step);
                                    for k in ref_pending.keys() {
                                        if k.0 > ref_step {
                                            break;
                                        }
                                        if ref_deferred_counted.insert(k.clone()) {
                                            ref_deferred += 1;
                                        }
                                    }
                                }
                                break;
                            }
                            let ((step, k), c) = first.remove_entry();
                            ref_deferred_counted.remove(&(step, k.clone()));
                            ref_pending_keys.remove(&k);
                            expected_keys.push((k, c));
                            ref_budget_rem -= 1;
                        }
                        assert_eq!(activated.len(), expected_keys.len());
                        for ((got_key, handle), (exp_key, exp_dag)) in
                            activated.into_iter().zip(expected_keys)
                        {
                            assert_eq!(got_key.as_str(), exp_key);
                            assert!(Arc::ptr_eq(dg.get(handle).expect("live"), &exp_dag));
                            assert_eq!(dg.handle_for(&got_key), Some(handle));
                            ref_live.insert(exp_key, (handle, exp_dag));
                        }
                        assert_eq!(dg.deferred(), ref_deferred);
                    }
                }
                // release live handle
                8 => {
                    if let Some(key_str) = ref_live.keys().next().cloned() {
                        let (handle, _) = ref_live[&key_str].clone();
                        let res = dg.release(handle);
                        if !ref_at_boundary {
                            assert_eq!(res, Err(DynamicError::NotAtStepBoundary));
                        } else {
                            assert_eq!(res, Ok(()));
                            ref_live.remove(&key_str);
                            stale_handles.push(handle);
                            assert!(dg.handle_for(&GraphKey::new(&key_str)).is_none());
                        }
                    }
                }
                // stale handle check
                _ => {
                    if !stale_handles.is_empty() {
                        let h = stale_handles[rng.range(stale_handles.len())];
                        assert!(matches!(dg.get(h), Err(DynamicError::GraphClosed { .. })));
                        if ref_at_boundary {
                            assert!(matches!(
                                dg.release(h),
                                Err(DynamicError::GraphClosed { .. })
                            ));
                        }
                    }
                }
            }

            assert_eq!(dg.step(), ref_step);
            assert_eq!(dg.at_boundary(), ref_at_boundary);
            assert_eq!(dg.live_count(), ref_live.len());
            assert_eq!(dg.pending_count(), ref_pending.len());
            assert!(dg.live_count() + dg.pending_count() <= max_graphs);
        }
    }
}
