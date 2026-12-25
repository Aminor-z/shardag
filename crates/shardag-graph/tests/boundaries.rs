//! Table-driven boundary and edge-case tests for `shardag-graph`.

use std::sync::Arc;

use shardag_graph::{
    DEFAULT_OUTPUT, DagBuilder, EventBus, EventBusError, EventStore, GraphError, OutputHandle,
    OutputLayout, RangedScope, TaskId, TaskOutputs, TaskPhase, output, validate_task_outputs,
};

#[test]
fn ranged_scope_overlap_exhaustive_grid() {
    let cases = [
        // (start_a, end_a, start_b, end_b, expected)
        (0, 0, 0, 0, false),
        (5, 5, 0, 10, false),
        (0, 10, 5, 5, false),
        (10, 5, 0, 10, true), // inverted bounds normalized to [5,10)
        (0, 5, 5, 10, false), // adjacent half-open
        (5, 10, 0, 5, false), // adjacent reversed
        (0, 5, 4, 10, true),  // partial overlap
        (0, 10, 3, 7, true),  // contained
        (3, 7, 0, 10, true),  // containing
        (2, 6, 2, 6, true),   // identical
        (0, 1, 0, 1, true),   // unit point
    ];
    for (sa, ea, sb, eb, expected) in cases {
        let a = RangedScope::new("buf", sa, ea);
        let b = RangedScope::new("buf", sb, eb);
        assert_eq!(
            a.overlaps(&b),
            expected,
            "[{sa},{ea}) vs [{sb},{eb}) same key"
        );
        let other = RangedScope::new("other", sb, eb);
        assert!(!a.overlaps(&other), "different keys must never overlap");
    }
}

#[test]
fn event_store_distinguishes_prefix_colliding_pairs_and_tracks_len() {
    let mut store = EventStore::new();
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);

    store.insert("ab", "c", TaskId::new(0), Arc::new(1u32));
    store.insert("a", "bc", TaskId::new(0), Arc::new(2u32));
    assert!(!store.is_empty());
    assert_eq!(store.len(), 2);

    assert_eq!(
        *store
            .get("ab", "c")
            .unwrap()
            .get(&TaskId::new(0))
            .unwrap()
            .clone()
            .downcast::<u32>()
            .unwrap(),
        1
    );
    assert_eq!(
        *store
            .get("a", "bc")
            .unwrap()
            .get(&TaskId::new(0))
            .unwrap()
            .clone()
            .downcast::<u32>()
            .unwrap(),
        2
    );
    assert!(store.get("abc", "").is_none());

    // Overwriting the same (event, key, producer) keeps len stable.
    store.insert("ab", "c", TaskId::new(0), Arc::new(9u32));
    assert_eq!(store.len(), 2);

    store.clear();
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);
}

#[test]
fn event_bus_capacity_and_step_boundaries() {
    assert_eq!(
        EventBus::new(0, 1, 1).err(),
        Some(EventBusError::InvalidCapacity)
    );
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        EventBus::new(u32::MAX as usize + 1, 1, 1).err(),
        Some(EventBusError::InvalidCapacity)
    );
    let mut bus = EventBus::new(1, 1, 0).expect("valid minimal config");
    bus.begin_step(5);
    assert_eq!(bus.step(), 5);
    bus.begin_step(4);
    assert_eq!(bus.step(), 5, "backward begin_step must be ignored");
}

#[test]
fn validate_task_outputs_boundary_cases() {
    let mut layout = OutputLayout::new(2, 12);
    let t0 = TaskId::new(0);
    let t1 = TaskId::new(1);

    let def0 = shardag_graph::OutputId::from_u32(0);
    let other_id = shardag_graph::OutputId::from_u32(1);
    let unbound_id = shardag_graph::OutputId::from_u32(2);
    layout.bind_default_id(t0, def0);
    layout.bind_producer(t1, other_id);
    for idx in 3..12 {
        layout.bind_producer(t0, shardag_graph::OutputId::from_u32(idx));
    }
    let named_slot = layout.ensure_named(t0, "n");
    let _ = named_slot;

    // Unbound id rejected.
    assert!(
        validate_task_outputs(
            &layout,
            t0,
            &[],
            &[],
            &TaskOutputs::new().with_id(unbound_id, 1u32),
        )
        .is_err()
    );

    // Wrong producer rejected.
    assert!(
        validate_task_outputs(
            &layout,
            t0,
            &[],
            &[],
            &TaskOutputs::new().with_id(other_id, 1u32),
        )
        .is_err()
    );

    // Out-of-bounds id rejected.
    assert!(
        validate_task_outputs(
            &layout,
            t0,
            &[],
            &[],
            &TaskOutputs::new().with_id(shardag_graph::OutputId::from_u32(99), 1u32),
        )
        .is_err()
    );

    // Default + default-bound id collision (no named outputs => fast path check).
    assert!(
        validate_task_outputs(
            &layout,
            t0,
            &[],
            &[],
            &TaskOutputs::new()
                .with(DEFAULT_OUTPUT, 1u32)
                .with_id(def0, 2u32),
        )
        .is_err()
    );

    // Default + named + default-bound id collision (`written_slots` BTreeSet path).
    assert!(
        validate_task_outputs(
            &layout,
            t0,
            &[],
            &[],
            &TaskOutputs::new()
                .with(DEFAULT_OUTPUT, 1u32)
                .with("n", 2u32)
                .with_id(def0, 3u32),
        )
        .is_err()
    );

    // Missing declared string output rejected.
    assert!(
        validate_task_outputs(&layout, t0, &["n".to_string()], &[], &TaskOutputs::new(),).is_err()
    );

    // Missing declared id output rejected on both `<= 8` and `> 8` id paths.
    assert!(validate_task_outputs(&layout, t0, &[], &[def0], &TaskOutputs::new(),).is_err());
    let mut nine_ids = TaskOutputs::new();
    let mut declared = Vec::new();
    for idx in 3..12 {
        let oid = shardag_graph::OutputId::from_u32(idx);
        nine_ids = nine_ids.with_id(oid, idx);
        declared.push(oid);
    }
    assert!(validate_task_outputs(&layout, t0, &[], &declared, &nine_ids).is_ok());
    declared.push(def0);
    assert!(validate_task_outputs(&layout, t0, &[], &declared, &nine_ids).is_err());
}

#[test]
fn pipe_resources_respects_task_phase_and_rejects_forged_output_handle() {
    let mut b = DagBuilder::new();
    b.use_pipes(true);
    let prepare = b.add_with_resources("prepare", &[], &["gpu"], |_| Ok(output(1u32)));
    let commit = b.add_with_resources("commit", &[], &["gpu"], |_| Ok(output(2u32)));
    b.set_priority(prepare, 1);
    b.set_priority(commit, 99);
    b.set_phase(prepare, TaskPhase::Prepare);
    b.set_phase(commit, TaskPhase::Commit);
    let dag = b.build().expect("phased piped dag builds cleanly");
    assert!(
        dag.dependencies(commit).contains(&prepare),
        "Prepare must precede Commit on the same piped resource regardless of priority"
    );

    let mut b2 = DagBuilder::new();
    let t0 = b2.add_id_task("t0", &[], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 1u32))
    });
    let t1 = b2.add_id_task("t1", &[], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 2u32))
    });
    let forged = OutputHandle::new(t1.default.id(), t0.task);
    b2.add_id_task("t2", &[forged], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 3u32))
    });
    assert!(matches!(
        b2.build(),
        Err(GraphError::MissingOutputId { .. })
    ));
}
