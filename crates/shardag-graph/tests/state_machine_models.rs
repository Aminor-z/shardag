//! Pure-`std` deterministic state-machine and differential model tests for
//! `shardag-graph` (`EventBus` and `ShardColumns::partition`).

use std::collections::{BTreeMap, HashMap};

use shardag_graph::{EventBus, EventBusError, ShardColumns, ShardLayout, SymbolHandle, TaskId};

/// Deterministic XorShift64* PRNG (zero external dependencies).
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

#[derive(Clone)]
struct RefKey {
    handle: SymbolHandle,
    last_used: u64,
    payloads: BTreeMap<TaskId, u32>,
}

#[test]
fn event_bus_matches_reference_model_across_seeded_sequences() {
    let key_names = [
        "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9", "ka", "kb",
    ];
    for &(seed, cap, quota, ttl) in &[
        (0x1111_2222_3333_4444, 3usize, 2usize, 1u64),
        (0xdead_beef_cafe_babe, 5usize, 1usize, 0u64),
        (0x0123_4567_89ab_cdef, 4usize, 4usize, 3u64),
        (0x9e37_79b9_7f4a_7c15, 2usize, 0usize, 2u64),
        (0xa5a5_5a5a_f0f0_0f0f, 6usize, 3usize, u64::MAX),
    ] {
        let mut rng = Rng(seed);
        let mut bus = EventBus::new(cap, quota, ttl).expect("valid config");

        let mut ref_step = 0u64;
        let mut ref_new = 0usize;
        let mut ref_deferred = 0usize;
        let mut ref_reaped = 0u64;
        let mut ref_live: HashMap<&'static str, RefKey> = HashMap::new();
        let mut stale_handles: Vec<SymbolHandle> = Vec::new();
        let mut all_seen_handles: Vec<(SymbolHandle, &'static str)> = Vec::new();

        for _ in 0..800 {
            match rng.range(10) {
                // begin_step (including same-step and invalid backward steps).
                0 | 1 => {
                    let next = match rng.range(5) {
                        0 => ref_step.saturating_sub(1),
                        1 => ref_step,
                        _ => ref_step + 1 + rng.range(3) as u64,
                    };
                    bus.begin_step(next);
                    if next >= ref_step {
                        ref_step = next;
                        ref_new = 0;
                        let mut expired = Vec::new();
                        for (&name, entry) in &mut ref_live {
                            entry.payloads.clear();
                            if ttl != u64::MAX && ref_step.saturating_sub(entry.last_used) > ttl {
                                expired.push(name);
                            }
                        }
                        for name in expired {
                            let removed = ref_live.remove(name).expect("present");
                            stale_handles.push(removed.handle);
                            ref_reaped += 1;
                        }
                    }
                }
                // end_step clears payloads without reaping keys.
                2 => {
                    bus.end_step();
                    for entry in ref_live.values_mut() {
                        entry.payloads.clear();
                    }
                }
                // intern
                3..=5 => {
                    let name = key_names[rng.range(key_names.len())];
                    let res = bus.intern(name);
                    if let Some(existing) = ref_live.get_mut(name) {
                        existing.last_used = ref_step;
                        assert_eq!(res, Ok(existing.handle));
                    } else if ref_new >= quota {
                        ref_deferred += 1;
                        assert_eq!(res, Err(EventBusError::NewKeyQuotaExceeded));
                    } else if ref_live.len() >= cap {
                        ref_deferred += 1;
                        assert_eq!(res, Err(EventBusError::CapacityExceeded));
                    } else {
                        let handle = res.expect("intern should succeed");
                        assert_eq!(bus.name(handle), Ok(name));
                        ref_new += 1;
                        ref_live.insert(
                            name,
                            RefKey {
                                handle,
                                last_used: ref_step,
                                payloads: BTreeMap::new(),
                            },
                        );
                        all_seen_handles.push((handle, name));
                    }
                }
                // publish + read
                6 | 7 => {
                    if !all_seen_handles.is_empty() {
                        let (handle, name) = all_seen_handles[rng.range(all_seen_handles.len())];
                        let producer = TaskId::new(rng.range(6));
                        let value = rng.range(1000) as u32;
                        let is_live = ref_live
                            .get(name)
                            .is_some_and(|entry| entry.handle == handle);
                        let pub_res = bus.publish(handle, producer, value);
                        if is_live {
                            assert_eq!(pub_res, Ok(()));
                            let entry = ref_live.get_mut(name).expect("live");
                            entry.last_used = ref_step;
                            entry.payloads.insert(producer, value);
                            let got = bus.read::<u32>(handle).expect("read live");
                            let expected: Vec<(TaskId, u32)> =
                                entry.payloads.iter().map(|(&p, &v)| (p, v)).collect();
                            let actual: Vec<(TaskId, u32)> =
                                got.into_iter().map(|(p, v)| (p, *v)).collect();
                            assert_eq!(actual, expected);
                        } else {
                            assert!(matches!(pub_res, Err(EventBusError::StaleSymbol { .. })));
                        }
                    }
                }
                // read stale handle
                8 => {
                    if !stale_handles.is_empty() {
                        let stale = stale_handles[rng.range(stale_handles.len())];
                        assert!(matches!(
                            bus.read::<u32>(stale),
                            Err(EventBusError::StaleSymbol { .. })
                        ));
                        assert!(matches!(
                            bus.name(stale),
                            Err(EventBusError::StaleSymbol { .. })
                        ));
                    }
                }
                // type mismatch check
                _ => {
                    if let Some(entry) = ref_live.values().find(|entry| !entry.payloads.is_empty())
                    {
                        assert!(matches!(
                            bus.read::<String>(entry.handle),
                            Err(EventBusError::TypeMismatch { .. })
                        ));
                    }
                }
            }

            assert_eq!(bus.step(), ref_step);
            assert_eq!(bus.live_keys(), ref_live.len());
            assert!(bus.live_keys() <= cap);
            assert_eq!(bus.new_keys_this_step(), ref_new);
            assert_eq!(bus.deferred(), ref_deferred);
            assert_eq!(bus.reaped(), ref_reaped);
            let ref_published = ref_live
                .values()
                .filter(|entry| !entry.payloads.is_empty())
                .count();
            assert_eq!(bus.published_count(), ref_published);
        }
    }
}

#[test]
fn shard_columns_partition_matches_naive_sort_across_500_trials() {
    let mut rng = Rng(0xc0ff_ee00_1234_5678);
    for _ in 0..500 {
        let total = match rng.range(8) {
            0 => 0u32,
            1 => 1u32,
            _ => 1 + rng.range(64) as u32,
        };
        let shard_len = 1 + rng.range(16) as u32;
        let layout = ShardLayout::new(total, shard_len);
        let entry_count = if total == 0 { 0 } else { rng.range(120) };
        let sorted_mode = rng.range(4) == 0;

        let mut entries: Vec<(u32, u32, u32)> = (0..entry_count)
            .map(|i| {
                let slot = match rng.range(6) {
                    0 => total.saturating_add(rng.range(10) as u32), // clamp test
                    _ => rng.range(total.max(1) as usize) as u32,
                };
                let ordinal = if sorted_mode {
                    i as u32
                } else {
                    rng.range(20) as u32 // duplicates + out-of-order
                };
                (slot, ordinal, i as u32)
            })
            .collect();
        if sorted_mode {
            entries.sort_by_key(|&(slot, ord, _)| (slot, ord));
        }

        let shard_count = layout.shard_count();
        if shard_count == 0 {
            assert!(ShardColumns::partition(layout, entries).is_err());
            continue;
        }

        let cols = ShardColumns::partition(layout, entries.clone()).expect("partition ok");
        let last_shard = shard_count - 1;
        let mut expected_buckets: Vec<Vec<(u32, u32)>> = vec![Vec::new(); shard_count as usize];
        for &(slot, ord, val) in &entries {
            let idx = if slot >= total {
                last_shard
            } else {
                slot / shard_len
            };
            expected_buckets[idx as usize].push((ord, val));
        }
        for bucket in &mut expected_buckets {
            bucket.sort_by_key(|&(ord, _)| ord);
        }

        assert_eq!(cols.len(), entries.len());
        assert_eq!(cols.is_empty(), entries.is_empty());
        for (idx, expected) in expected_buckets.iter().enumerate() {
            let view = cols.view(idx as u32).expect("view in bounds");
            let actual: Vec<(u32, u32)> = view.iter().map(|(ord, &v)| (ord, v)).collect();
            assert_eq!(&actual, expected);
        }
        assert!(cols.view(shard_count).is_none());

        let mut expected_ordered: Vec<(u32, u32)> = entries
            .into_iter()
            .map(|(_, ord, val)| (ord, val))
            .collect();
        expected_ordered.sort_by_key(|&(ord, _)| ord);
        let actual_ordered = cols.into_ordered_entries();
        assert_eq!(
            actual_ordered
                .iter()
                .map(|&(ord, _)| ord)
                .collect::<Vec<_>>(),
            expected_ordered
                .iter()
                .map(|&(ord, _)| ord)
                .collect::<Vec<_>>()
        );
        // Verify value multiset per ordinal matches exactly.
        let mut by_ord_actual: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut by_ord_expected: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (ord, val) in actual_ordered {
            by_ord_actual.entry(ord).or_default().push(val);
        }
        for (ord, val) in expected_ordered {
            by_ord_expected.entry(ord).or_default().push(val);
        }
        for v in by_ord_actual.values_mut() {
            v.sort_unstable();
        }
        for v in by_ord_expected.values_mut() {
            v.sort_unstable();
        }
        assert_eq!(by_ord_actual, by_ord_expected);
    }
}
