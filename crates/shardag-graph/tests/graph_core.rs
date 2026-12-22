use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use shardag_graph::*;

fn make_ctx(
    tasks: usize,
    layout: Arc<OutputLayout>,
    liveness: Arc<OutputLiveness>,
    env: Option<Arc<dyn std::any::Any + Send + Sync>>,
    event_emits: Vec<Vec<(String, String)>>,
) -> (TaskContext, Arc<RwLock<OutputStore>>) {
    let store = Arc::new(RwLock::new(OutputStore::new(tasks, layout.named_count())));
    let events = Arc::new(Mutex::new(EventStore::new()));
    let ctx = TaskContext::new(
        Arc::clone(&store),
        events,
        layout,
        liveness,
        env,
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
        event_emits,
    );
    (ctx, store)
}

#[test]
fn output_validation_liveness_and_store_roundtrip() {
    let mut layout = OutputLayout::new(2, 2);
    layout.bind_default_id(0, 0);
    layout.bind_producer(0, 1);
    let named_slot = layout.ensure_named(0, "extra");
    let layout = Arc::new(layout);
    let liveness = Arc::new(OutputLiveness::new(vec![true, false], vec![true, false]));

    let (root, store) = make_ctx(2, Arc::clone(&layout), Arc::clone(&liveness), Some(Arc::new(99u64)), vec![vec![], vec![]]);
    let ctx0 = root.for_task(0);
    assert_eq!(ctx0.task_id(), 0);
    assert_eq!(*ctx0.env::<u64>().unwrap(), 99);
    assert!(ctx0.is_consumed(DEFAULT_OUTPUT));
    assert!(ctx0.is_consumed_id(0));
    assert!(ctx0.is_consumed_id(1));
    assert!(!ctx0.is_consumed("extra"));

    // Cross-task write rejected before mutating store.
    let err = validate_task_outputs(&layout, 1, &[], &[], &TaskOutputs::new().with_id(1, 42u32))
        .unwrap_err();
    assert!(err.message.contains("attempted to write"));

    // Duplicate id write rejected.
    let dup = TaskOutputs::new().with_id(1, 1u32).with_id(1, 2u32);
    assert!(validate_task_outputs(&layout, 0, &[], &[], &dup).is_err());

    // Unknown id rejected.
    assert!(validate_task_outputs(&layout, 0, &[], &[], &TaskOutputs::new().with_id(99, 1u32)).is_err());

    // Record valid outputs; unconsumed "extra" released immediately.
    let vals = TaskOutputs::single(10u32)
        .with_id(1, "hello")
        .with("extra", 77u8);
    let released = validate_and_record_outputs(
        &layout,
        &store,
        0,
        false,
        &[],
        &[1],
        &[1, 0],
        &[false, false],
        &[1, 0],
        &[false, false],
        vals,
    )
    .unwrap();
    assert_eq!(released, 1);
    assert_eq!(store.read().unwrap().get(OutputSlot::Named(named_slot)).is_none(), true);

    let ctx1 = root.for_task(1);
    assert_eq!(*ctx1.get::<u32>(0).unwrap(), 10);
    assert_eq!(*ctx1.get_id::<&str>(1).unwrap(), "hello");
    assert_eq!(*ctx1.get_key::<u32>(OutputKey::from_slot(OutputSlot::Default(0))).unwrap(), 10);
    assert_eq!(ctx1.take::<u32>(0).unwrap(), 10);
    assert!(!ctx1.contains(0));
}

#[test]
fn local_dispatch_active_suppresses_self_preemption() {
    let layout = Arc::new(OutputLayout::new(1, 0));
    let liveness = Arc::new(OutputLiveness::new(vec![false], vec![]));
    let store = Arc::new(RwLock::new(OutputStore::new(1, 0)));
    let events = Arc::new(Mutex::new(EventStore::new()));
    let preempt = Arc::new(AtomicBool::new(true));
    let ctx = TaskContext::new(
        store,
        events,
        layout,
        liveness,
        None,
        Arc::new(AtomicBool::new(false)),
        preempt,
        vec![vec![]],
    )
    .for_task(0);

    assert!(ctx.preempt_requested());
    let prev = set_local_dispatch_active(true);
    assert!(!prev);
    assert!(local_dispatch_active());
    assert!(!ctx.preempt_requested());
    set_local_dispatch_active(prev);
    assert!(ctx.preempt_requested());
}

#[test]
fn static_event_store_orders_by_task_id_and_rejects_undeclared() {
    let layout = Arc::new(OutputLayout::new(3, 0));
    let liveness = Arc::new(OutputLiveness::new(vec![false; 3], vec![]));
    let emits = vec![
        vec![("hit".to_string(), "k".to_string())],
        vec![("hit".to_string(), "k".to_string())],
        vec![],
    ];
    let (root, _) = make_ctx(3, layout, liveness, None, emits);

    // Emit out of TaskId order.
    root.for_task(1).emit("hit", "k", 20u32).unwrap();
    root.for_task(0).emit("hit", "k", 10u32).unwrap();
    assert!(root.for_task(2).emit("hit", "k", 30u32).is_err());

    let collected = root.for_task(2).events::<u32>("hit", "k").unwrap();
    let pairs: Vec<(TaskId, u32)> = collected.into_iter().map(|(id, v)| (id, *v)).collect();
    assert_eq!(pairs, vec![(0, 10), (1, 20)]);
}

#[test]
fn event_bus_enforces_capacity_quota_ttl_and_stale_handles() {
    assert_eq!(
        EventBus::new(0, 2, 1).err(),
        Some(EventBusError::InvalidCapacity)
    );

    let mut bus = EventBus::new(2, 2, 1).unwrap();
    bus.begin_step(1);
    let a = bus.intern("a").unwrap();
    let b = bus.intern("b").unwrap();
    assert_eq!(bus.intern("a").unwrap(), a);
    assert_eq!(bus.new_keys_this_step(), 2);

    // Quota exhausted before capacity check.
    assert_eq!(bus.intern("c"), Err(EventBusError::NewKeyQuotaExceeded));
    assert_eq!(bus.deferred(), 1);

    // Publish out of TaskId order; reads must be sorted.
    bus.publish(a, 5, 50u32).unwrap();
    bus.publish(a, 2, 20u32).unwrap();
    bus.publish(a, 2, 21u32).unwrap();
    assert_eq!(bus.published_count(), 1);
    let read: Vec<(TaskId, u32)> = bus.read::<u32>(a).unwrap().into_iter().map(|(t, v)| (t, *v)).collect();
    assert_eq!(read, vec![(2, 21), (5, 50)]);

    // Next step clears payloads and hits capacity limit for new key.
    bus.begin_step(2);
    assert_eq!(bus.published_count(), 0);
    assert_eq!(bus.read::<u32>(a).unwrap().len(), 0);
    assert_eq!(bus.intern("c"), Err(EventBusError::CapacityExceeded));
    assert_eq!(bus.deferred(), 2);

    // Touch `a` at step 2; `b` stays at last_used_step = 1.
    let _ = bus.intern("a").unwrap();
    bus.begin_step(3);
    assert_eq!(bus.reaped(), 1);
    assert_eq!(bus.live_keys(), 1);
    assert!(matches!(bus.name(b), Err(EventBusError::StaleSymbol { .. })));

    // Reusing freed slot bumps generation so old `b` remains stale.
    let c = bus.intern("c").unwrap();
    assert_eq!(c.id(), b.id());
    assert_ne!(c.generation(), b.generation());
    assert_eq!(bus.name(c).unwrap(), "c");
    assert!(matches!(bus.publish(b, 0, 1u32), Err(EventBusError::StaleSymbol { .. })));

    bus.end_step();
    assert_eq!(bus.published_count(), 0);
}

#[test]
fn external_nodes_are_first_class_in_builder_and_registry() {
    let mut reg = DagRegistry::new("gfx");
    let prep = reg.register("prepare", |_| Ok(output(7u32))).unwrap();
    let gpu = reg
        .register_external("dispatch", DeviceClass::Gpu, &[prep], |ctx| {
            let v = *ctx.get::<u32>(0)?;
            Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(v))
                .with_deadline(Duration::from_millis(5)))
        })
        .unwrap();
    let disk_data: DataHandle<Vec<u8>> = reg
        .register_external_data_task("read_blob", DeviceClass::DiskIo, &[gpu], |_ctx| {
            Ok(ExternalSubmitRequest::new(
                DeviceClass::DiskIo,
                Arc::new("blob"),
            ))
        })
        .unwrap();
    let id_task = reg
        .register_external_id_task(
            "net_fetch",
            DeviceClass::NetIo,
            &[],
            &["resp"],
            &["net"],
            |_reg| {
                |_ctx| {
                    Ok(ExternalSubmitRequest::new(
                        DeviceClass::Custom(9),
                        Arc::new(1u8),
                    ))
                }
            },
        )
        .unwrap();
    assert_eq!(id_task.outputs.len(), 1);

    let dag = reg.build().unwrap();
    assert!(dag.has_external());
    assert_eq!(dag.external_task_count(), 3);
    assert_eq!(dag.task(prep).exec_kind(), ExecKind::Cpu);
    assert!(!dag.task(prep).is_external());
    assert_eq!(dag.task(gpu).exec_kind(), ExecKind::External(DeviceClass::Gpu));
    assert!(dag.task(gpu).is_external());
    assert!(dag.task(gpu).external_prepare().is_some());
    assert_eq!(
        dag.task(disk_data.task()).exec_kind(),
        ExecKind::External(DeviceClass::DiskIo)
    );
    assert_eq!(
        dag.task(id_task.task).exec_kind(),
        ExecKind::External(DeviceClass::NetIo)
    );
    assert_eq!(dag.dependencies(gpu), &[prep]);
    assert_eq!(dag.dependencies(disk_data.task()), &[gpu]);
}

#[test]
fn modules_fuse_with_scoped_and_global_tags() {
    let mut reg = DagRegistry::new("");
    let mut mods = DagModules::new();
    mods.define::<RegistryError, _>(&mut reg, "physics", |m| {
        let a = m.register("step_a", |_| Ok(output(1u32)))?;
        m.tag_task(a, &["stage"]);
        m.tag_task_global(a, &["global.sim"]);
        let b = m.register("step_b", |_| Ok(output(2u32)))?;
        m.after_task_tag(b, "stage");
        Ok(())
    })
    .unwrap();
    mods.define::<RegistryError, _>(&mut reg, "render", |m| {
        let draw = m.register("draw", |_| Ok(output(3u32)))?;
        m.after_global_task_tag(draw, "global.sim");
        Ok(())
    })
    .unwrap();

    assert_eq!(mods.module_count(), 2);
    assert_eq!(mods.module("physics").unwrap().tasks, 2);
    assert_eq!(mods.module("render").unwrap().tasks, 1);
    let draw = reg.task_id("render/draw").unwrap();
    let step_a = reg.task_id("physics/step_a").unwrap();
    assert_eq!(reg.module_of(draw), Some("render"));
    assert_eq!(reg.module_of(step_a), Some("physics"));

    let dag = mods.build(reg).unwrap();
    assert_eq!(dag.dependencies(draw), &[step_a]);
}

#[test]
fn phase_scope_and_ranged_conflicts_are_validated() {
    // Disjoint ranges may run concurrently.
    let mut b = DagBuilder::new();
    let a = b.add("a", |_| Ok(output(())));
    let c = b.add("c", |_| Ok(output(())));
    b.set_phase(a, TaskPhase::Run);
    b.set_phase(c, TaskPhase::Run);
    b.declare_write_range(a, "buf", 0, 10);
    b.declare_write_range(c, "buf", 10, 20);
    assert!(b.build().is_ok());

    // Overlapping ranges conflict without dependency.
    let mut b = DagBuilder::new();
    let a = b.add("a", |_| Ok(output(())));
    let c = b.add("c", |_| Ok(output(())));
    b.set_phase(a, TaskPhase::Run);
    b.set_phase(c, TaskPhase::Run);
    b.declare_write_range(a, "buf", 0, 11);
    b.declare_write_range(c, "buf", 10, 20);
    assert!(matches!(b.build(), Err(GraphError::WriteConflict { .. })));

    // Read-only phase cannot declare write.
    let mut b = DagBuilder::new();
    let a = b.add("a", |_| Ok(output(())));
    b.set_phase(a, TaskPhase::Prepare);
    b.declare_write(a, "world");
    assert!(matches!(b.build(), Err(GraphError::ReadOnlyPhaseWrite { .. })));

    // Multiple commit sinks rejected.
    let mut b = DagBuilder::new();
    let a = b.add("a", |_| Ok(output(())));
    let c = b.add("c", |_| Ok(output(())));
    b.set_phase(a, TaskPhase::Commit);
    b.set_phase(c, TaskPhase::Commit);
    assert!(matches!(b.build(), Err(GraphError::MultipleCommitSinks { .. })));

    // Cycle detected.
    let mut b = DagBuilder::new();
    let a = b.add("a", |_| Ok(output(())));
    let c = b.add_with_deps("c", &[a], |_| Ok(output(())));
    b.add_dependency(a, c);
    assert!(matches!(b.build(), Err(GraphError::Cycle { .. })));

    // Missing event producer rejected.
    let mut b = DagBuilder::new();
    let a = b.add("a", |_| Ok(output(())));
    b.join_event(a, "ev", "missing");
    assert!(matches!(b.build(), Err(GraphError::MissingEventProducer { .. })));
}

#[test]
fn event_store_overwrite_and_missing_lookup() {
    let mut store = EventStore::new();
    assert!(store.get("ev", "k").is_none());
    store.insert("ev", "k", 1, Arc::new(10u32));
    store.insert("ev", "k", 1, Arc::new(20u32));
    store.insert("ev", "k2", 0, Arc::new(30u32));
    assert!(store.get("ev", "missing").is_none());
    let map = store.get("ev", "k").unwrap();
    assert_eq!(map.len(), 1);
    assert_eq!(*map[&1].downcast_ref::<u32>().unwrap(), 20);
    assert_eq!(*store.get("ev", "k2").unwrap()[&0].downcast_ref::<u32>().unwrap(), 30);
}

#[test]
fn external_submit_request_typed_and_output_validation_many_ids() {
    let req = ExternalSubmitRequest::typed(DeviceClass::Gpu, 42u64);
    assert_eq!(req.class, DeviceClass::Gpu);
    assert_eq!(*req.payload.downcast_ref::<u64>().unwrap(), 42);

    let mut layout = OutputLayout::new(1, 10);
    for id in 0..10 {
        layout.bind_producer(0, id);
    }
    let mut ok_out = TaskOutputs::new();
    for id in 0..10 {
        ok_out = ok_out.with_id(id, id);
    }
    assert!(validate_task_outputs(&layout, 0, &[], &[], &ok_out).is_ok());

    let dup_large = ok_out.with_id(3, 99u32);
    assert!(validate_task_outputs(&layout, 0, &[], &[], &dup_large).is_err());

    let dup_small = TaskOutputs::new().with_id(0, 1u32).with_id(0, 2u32);
    assert!(validate_task_outputs(&layout, 0, &[], &[], &dup_small).is_err());
}

#[test]
fn conflict_phase_barriers_and_ranged_conflicts_are_exact() {
    let mut b = DagBuilder::new();
    let r_a = b.add("r_a", |_| Ok(output(())));
    let r_disjoint = b.add("r_disjoint", |_| Ok(output(())));
    let w_a_overlap = b.add("w_a_overlap", |_| Ok(output(())));
    let w_plain_a = b.add("w_plain_a", |_| Ok(output(())));
    let w_other = b.add("w_other", |_| Ok(output(())));
    b.set_phase(r_a, TaskPhase::Prepare);
    b.set_phase(r_disjoint, TaskPhase::Prepare);
    b.set_phase(w_a_overlap, TaskPhase::Run);
    b.set_phase(w_plain_a, TaskPhase::Commit);
    b.set_phase(w_other, TaskPhase::Run);
    b.declare_read_range(r_a, "buf", 0, 10);
    b.declare_read_range(r_disjoint, "buf", 20, 30);
    b.declare_write_range(w_a_overlap, "buf", 5, 15);
    b.declare_write(w_plain_a, "buf");
    b.declare_write(w_other, "unrelated");
    b.enforce_conflict_phase_barriers();
    let dag = b.build().unwrap();
    assert_eq!(dag.dependencies(w_a_overlap), &[r_a]);
    assert!(dag.dependencies(w_other).is_empty());
    assert_eq!(dag.dependencies(w_plain_a), &[r_a, r_disjoint, w_a_overlap]);

    // Plain read vs ranged write without dependency conflicts.
    let mut b = DagBuilder::new();
    let reader = b.add("reader", |_| Ok(output(())));
    let writer = b.add("writer", |_| Ok(output(())));
    b.set_phase(reader, TaskPhase::Prepare);
    b.set_phase(writer, TaskPhase::Run);
    b.declare_read(reader, "buf");
    b.declare_write_range(writer, "buf", 0, 8);
    assert!(matches!(b.build(), Err(GraphError::ReadWriteConflict { .. })));

    // Plain write vs ranged write without dependency conflicts.
    let mut b = DagBuilder::new();
    let w1 = b.add("w1", |_| Ok(output(())));
    let w2 = b.add("w2", |_| Ok(output(())));
    b.set_phase(w1, TaskPhase::Run);
    b.set_phase(w2, TaskPhase::Run);
    b.declare_write(w1, "buf");
    b.declare_write_range(w2, "buf", 0, 8);
    assert!(matches!(b.build(), Err(GraphError::WriteConflict { .. })));
}

#[test]
fn output_tags_dedup_preserving_first_seen_order() {
    let mut b = DagBuilder::new();
    let a = b.add("a", |_| Ok(TaskOutputs::new().with("x", 1u32).with("y", 2u32)));
    let join = b.add("join", |_| Ok(output(())));
    b.tag_output(a, "x", &["t"]);
    b.tag_output(a, "y", &["t"]);
    b.tag_output(a, "x", &["t"]);
    b.join_output_tag(join, "t");
    let dag = b.build().unwrap();
    assert_eq!(
        dag.output_tags(),
        &[
            (a, "x".to_string(), "t".to_string()),
            (a, "y".to_string(), "t".to_string()),
        ]
    );
    assert_eq!(
        dag.dependency_outputs(join),
        &[(a, "x".to_string()), (a, "y".to_string())]
    );
}
