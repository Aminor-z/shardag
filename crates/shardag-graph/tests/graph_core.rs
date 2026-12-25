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
        None,
        Arc::new(std::sync::atomic::AtomicU8::new(0)),
        None,
        None,
        Arc::new(event_emits),
    );
    (ctx, store)
}

#[test]
fn output_validation_liveness_and_store_roundtrip() {
    let t0 = TaskId::new(0);
    let t1 = TaskId::new(1);
    let o0 = OutputId::from_u32(0);
    let o1 = OutputId::from_u32(1);
    let o99 = OutputId::from_u32(99);

    let mut layout = OutputLayout::new(2, 2);
    layout.bind_default_id(t0, o0);
    layout.bind_producer(t0, o1);
    let named_slot = layout.ensure_named(t0, "extra");
    let layout = Arc::new(layout);
    let liveness = Arc::new(
        OutputLiveness::new(vec![true, false], vec![true, false])
            .with_sole_consumer(vec![Some(t1), None], vec![Some(t1), None]),
    );

    let (root, store) = make_ctx(
        2,
        Arc::clone(&layout),
        Arc::clone(&liveness),
        Some(Arc::new(99u64)),
        vec![vec![], vec![]],
    );
    let ctx0 = root.for_task(t0);
    assert_eq!(ctx0.task_id(), t0);
    assert_eq!(*ctx0.env::<u64>().unwrap(), 99);
    assert!(ctx0.is_consumed(DEFAULT_OUTPUT));
    assert!(ctx0.is_consumed_id(o0));
    assert!(ctx0.is_consumed_id(o1));
    assert!(!ctx0.is_consumed("extra"));

    // Cross-task write rejected before mutating store.
    let err = validate_task_outputs(
        &layout,
        t1,
        &[],
        &[],
        &TaskOutputs::new().with_id(o1, 42u32),
    )
    .unwrap_err();
    assert!(err.message.contains("attempted to write"));

    // Duplicate id write rejected.
    let dup = TaskOutputs::new().with_id(o1, 1u32).with_id(o1, 2u32);
    assert!(validate_task_outputs(&layout, t0, &[], &[], &dup).is_err());

    // Unknown id rejected.
    assert!(
        validate_task_outputs(
            &layout,
            t0,
            &[],
            &[],
            &TaskOutputs::new().with_id(o99, 1u32)
        )
        .is_err()
    );

    // Record valid outputs; unconsumed "extra" released immediately.
    let vals = TaskOutputs::single(10u32)
        .with_id(o1, "hello")
        .with("extra", 77u8);
    let released = validate_and_record_outputs(
        &layout,
        &store,
        t0,
        false,
        &[],
        &[o1],
        &[1, 0],
        &[false, false],
        &[1, 0],
        &[false, false],
        vals,
    )
    .unwrap();
    assert_eq!(released, 1);
    assert!(
        store
            .read()
            .unwrap()
            .get(OutputSlot::Named(named_slot))
            .is_none()
    );

    let ctx1 = root.for_task(t1);
    assert_eq!(*ctx1.get::<u32>(t0).unwrap(), 10);
    assert_eq!(*ctx1.get_id::<&str>(o1).unwrap(), "hello");
    assert_eq!(
        *ctx1
            .get_key::<u32>(OutputKey::from_slot(OutputSlot::Default(t0)))
            .unwrap(),
        10
    );
    assert_eq!(ctx1.take::<u32>(t0).unwrap(), 10);
    assert!(!ctx1.contains(t0));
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
        None,
        Arc::new(std::sync::atomic::AtomicU8::new(0)),
        Some(preempt),
        None,
        Arc::new(vec![vec![]]),
    )
    .for_task(TaskId::new(0));

    assert!(ctx.preempt_requested());
    {
        let _guard = LocalDispatchGuard::enter();
        assert!(local_dispatch_active());
        assert!(!ctx.preempt_requested());
    }
    assert!(!local_dispatch_active());
    assert!(ctx.preempt_requested());
}

#[test]
fn phase2_graph_validation_empty_data_and_non_sync_external_op() {
    // Empty range never overlaps.
    assert!(!RangedScope::new("buf", 5, 5).overlaps(&RangedScope::new("buf", 0, 10)));

    // Forged OutputHandle pointing at wrong producer is rejected.
    let mut b = DagBuilder::new();
    let a = b.add_id_task("a", &[], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 1u32))
    });
    let b_task = b.add_id_task("b", &[], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 2u32))
    });
    let forged = OutputHandle::new(b_task.default.id(), a.task);
    b.add_id_task("c", &[forged], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 3u32))
    });
    assert!(matches!(b.build(), Err(GraphError::MissingOutputId { .. })));

    // Empty EventStore / clear / len and EventBus invalid capacity + monotonic step.
    let mut store = EventStore::new();
    assert!(store.is_empty());
    store.insert("e", "k", TaskId::new(0), Arc::new(1u32));
    assert_eq!(store.len(), 1);
    store.clear();
    assert!(store.is_empty());
    let mut bus = EventBus::new(4, 4, 2).unwrap();
    bus.begin_step(5);
    bus.begin_step(3);
    assert_eq!(bus.step(), 5);

    // Empty data registration succeeds without returning ShardLayoutError::Empty.
    let mut reg = DagRegistry::new("phase2");
    let _empty = reg.register_data::<u32, _>("empty", Vec::new()).unwrap();

    // `!Sync` request payload can implement ExternalOp and use `register_external_op_owned`.
    struct NonSyncOp;
    impl ExternalOp for NonSyncOp {
        type Req = std::cell::RefCell<u32>;
        type Resp = u32;
        const CLASS: DeviceClass = DeviceClass::Gpu;
    }
    assert!(
        reg.register_external_op_owned::<NonSyncOp, _>("op", &[], &[], None, |_| {
            Ok(std::cell::RefCell::new(7u32))
        })
        .is_ok()
    );
}

#[test]
fn audit2_qualify_module_rollback_duplicate_and_shard_overflow() {
    // 1. Namespace prefix matching module name must not collapse or collide.
    let mut reg = DagRegistry::new("a");
    let mut mods = DagModules::new();
    mods.define::<RegistryError, _>(&mut reg, "a.b", |m| {
        m.register("t", |_| Ok(output(1u32)))?;
        Ok(())
    })
    .unwrap();
    mods.define::<RegistryError, _>(&mut reg, "b", |m| {
        m.register("t", |_| Ok(output(2u32)))?;
        Ok(())
    })
    .unwrap();
    assert_eq!(reg.module_of(TaskId::new(0)), Some("a.b"));
    assert_eq!(reg.module_of(TaskId::new(1)), Some("b"));

    // 2. Duplicate module name rejected.
    assert!(
        mods.define::<RegistryError, _>(&mut reg, "b", |m| {
            m.register("x", |_| Ok(output(3u32)))?;
            Ok(())
        })
        .is_err()
    );

    // 3. Failing `define` rolls back partial tasks/names cleanly.
    let before = reg.task_count();
    let err = mods.define::<RegistryError, _>(&mut reg, "partial", |m| {
        m.register("ok1", |_| Ok(output(1u32)))?;
        Err(RegistryError::InvalidGraph("abort".to_string()))
    });
    assert!(err.is_err());
    assert_eq!(reg.task_count(), before);
    assert!(mods.module("partial").is_none());
    // Retry succeeds because `partial/ok1` was rolled back.
    mods.define::<RegistryError, _>(&mut reg, "partial", |m| {
        m.register("ok1", |_| Ok(output(1u32)))?;
        Ok(())
    })
    .unwrap();

    // 4. Huge shard_count returns Overflow instead of OOM aborting.
    let huge = ShardLayout::new(u32::MAX, 1);
    assert!(matches!(
        ShardColumns::<u32>::partition(huge, std::iter::empty()),
        Err(ShardLayoutError::Overflow)
    ));
}

#[test]
fn static_event_store_orders_by_task_id_and_rejects_undeclared() {
    let t0 = TaskId::new(0);
    let t1 = TaskId::new(1);
    let t2 = TaskId::new(2);
    let layout = Arc::new(OutputLayout::new(3, 0));
    let liveness = Arc::new(OutputLiveness::new(vec![false; 3], vec![]));
    let emits = vec![
        vec![("hit".to_string(), "k".to_string())],
        vec![("hit".to_string(), "k".to_string())],
        vec![],
    ];
    let (root, _) = make_ctx(3, layout, liveness, None, emits);

    // Emit out of TaskId order.
    root.for_task(t1).emit("hit", "k", 20u32).unwrap();
    root.for_task(t0).emit("hit", "k", 10u32).unwrap();
    assert!(root.for_task(t2).emit("hit", "k", 30u32).is_err());

    let collected = root.for_task(t2).events::<u32>("hit", "k").unwrap();
    let pairs: Vec<(TaskId, u32)> = collected.into_iter().map(|(id, v)| (id, *v)).collect();
    assert_eq!(pairs, vec![(t0, 10), (t1, 20)]);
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
    let t0 = TaskId::new(0);
    let t2 = TaskId::new(2);
    let t5 = TaskId::new(5);
    bus.publish(a, t5, 50u32).unwrap();
    bus.publish(a, t2, 20u32).unwrap();
    bus.publish(a, t2, 21u32).unwrap();
    assert_eq!(bus.published_count(), 1);
    let read: Vec<(TaskId, u32)> = bus
        .read::<u32>(a)
        .unwrap()
        .into_iter()
        .map(|(t, v)| (t, *v))
        .collect();
    assert_eq!(read, vec![(t2, 21), (t5, 50)]);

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
    assert!(matches!(
        bus.name(b),
        Err(EventBusError::StaleSymbol { .. })
    ));

    // Reusing freed slot bumps generation so old `b` remains stale.
    let c = bus.intern("c").unwrap();
    assert_eq!(c.id(), b.id());
    assert_ne!(c.generation(), b.generation());
    assert_eq!(bus.name(c).unwrap(), "c");
    assert!(matches!(
        bus.publish(b, t0, 1u32),
        Err(EventBusError::StaleSymbol { .. })
    ));

    bus.end_step();
    assert_eq!(bus.published_count(), 0);
}

#[test]
fn external_nodes_are_first_class_in_builder_and_registry() {
    let mut reg = DagRegistry::new("gfx");
    let prep = reg.register("prepare", |_| Ok(output(7u32))).unwrap();
    let gpu = reg
        .register_external("dispatch", DeviceClass::Gpu, &[prep], |ctx| {
            let v = *ctx.get::<u32>(TaskId::new(0))?;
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
    assert_eq!(
        dag.task(gpu).exec_kind(),
        ExecKind::External(DeviceClass::Gpu)
    );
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
    assert!(matches!(
        b.build(),
        Err(GraphError::ReadOnlyPhaseWrite { .. })
    ));

    // Multiple commit sinks rejected.
    let mut b = DagBuilder::new();
    let a = b.add("a", |_| Ok(output(())));
    let c = b.add("c", |_| Ok(output(())));
    b.set_phase(a, TaskPhase::Commit);
    b.set_phase(c, TaskPhase::Commit);
    assert!(matches!(
        b.build(),
        Err(GraphError::MultipleCommitSinks { .. })
    ));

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
    assert!(matches!(
        b.build(),
        Err(GraphError::MissingEventProducer { .. })
    ));
}

#[test]
fn event_store_overwrite_and_missing_lookup() {
    let t0 = TaskId::new(0);
    let t1 = TaskId::new(1);
    let mut store = EventStore::new();
    assert!(store.get("ev", "k").is_none());
    store.insert("ev", "k", t1, Arc::new(10u32));
    store.insert("ev", "k", t1, Arc::new(20u32));
    store.insert("ev", "k2", t0, Arc::new(30u32));
    assert!(store.get("ev", "missing").is_none());
    let map = store.get("ev", "k").unwrap();
    assert_eq!(map.len(), 1);
    assert_eq!(*map[&t1].downcast_ref::<u32>().unwrap(), 20);
    assert_eq!(
        *store.get("ev", "k2").unwrap()[&t0]
            .downcast_ref::<u32>()
            .unwrap(),
        30
    );
}

#[test]
fn external_submit_request_typed_and_output_validation_many_ids() {
    let req = ExternalSubmitRequest::typed(DeviceClass::Gpu, 42u64);
    assert_eq!(req.class, DeviceClass::Gpu);
    assert_eq!(*req.payload.downcast_ref::<u64>().unwrap(), 42);

    let t0 = TaskId::new(0);
    let mut layout = OutputLayout::new(1, 10);
    for id in 0..10 {
        layout.bind_producer(t0, OutputId::new(id));
    }
    let mut ok_out = TaskOutputs::new();
    for id in 0..10 {
        ok_out = ok_out.with_id(OutputId::new(id), id);
    }
    assert!(validate_task_outputs(&layout, t0, &[], &[], &ok_out).is_ok());

    let dup_large = ok_out.with_id(OutputId::from_u32(3), 99u32);
    assert!(validate_task_outputs(&layout, t0, &[], &[], &dup_large).is_err());

    let o0 = OutputId::from_u32(0);
    let dup_small = TaskOutputs::new().with_id(o0, 1u32).with_id(o0, 2u32);
    assert!(validate_task_outputs(&layout, t0, &[], &[], &dup_small).is_err());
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
    assert!(matches!(
        b.build(),
        Err(GraphError::ReadWriteConflict { .. })
    ));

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
    let a = b.add("a", |_| {
        Ok(TaskOutputs::new().with("x", 1u32).with("y", 2u32))
    });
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

#[test]
fn newtype_ids_preserve_layout_and_traits() {
    assert_eq!(std::mem::size_of::<TaskId>(), std::mem::size_of::<u32>());
    assert_eq!(
        std::mem::size_of::<ResourceId>(),
        std::mem::size_of::<u32>()
    );
    assert_eq!(std::mem::size_of::<OutputId>(), std::mem::size_of::<u32>());

    let t = TaskId::new(7);
    assert_eq!(t.index(), 7);
    assert_eq!(t.raw(), 7);
    assert_eq!(TaskId::from_u32(7), t);
    assert_eq!(TaskId::from(7u32), t);
    assert_eq!(t.to_string(), "7");
    assert!(TaskId::new(2) < t);

    let r = ResourceId::new(3);
    assert_eq!(r.index(), 3);
    assert_eq!(r.raw(), 3);
    assert_eq!(ResourceId::from_u32(3), r);
    assert_eq!(ResourceId::from(3u32), r);
    assert_eq!(r.to_string(), "3");
    assert!(ResourceId::new(1) < r);

    let o = OutputId::new(11);
    assert_eq!(o.index(), 11);
    assert_eq!(o.raw(), 11);
    assert_eq!(OutputId::from_u32(11), o);
    assert_eq!(OutputId::from(11u32), o);
    assert_eq!(o.to_string(), "11");
    assert!(OutputId::new(4) < o);
}

#[test]
fn typed_output_roundtrip_mismatch_and_retain() {
    let t0 = TaskId::new(0);
    let t1 = TaskId::new(1);
    let o0 = OutputId::from_u32(0);
    let handle = OutputHandle::new(o0, t0);
    let typed_ok: TypedOutput<u64> = TypedOutput::new(handle);
    let typed_wrong: TypedOutput<String> = TypedOutput::new(handle);
    assert_eq!(typed_ok.id(), o0);
    assert_eq!(typed_ok.producer(), t0);
    assert_eq!(typed_ok.handle(), handle);

    let mut layout = OutputLayout::new(2, 1);
    layout.bind_producer(t0, o0);
    let layout = Arc::new(layout);
    let liveness = Arc::new(OutputLiveness::new(vec![false, false], vec![true]));
    let (root, store) = make_ctx(2, Arc::clone(&layout), liveness, None, vec![vec![], vec![]]);

    let vals = TaskOutputs::new().with_typed(typed_ok, 1234u64);
    validate_and_record_outputs(
        &layout,
        &store,
        t0,
        false,
        &[],
        &[o0],
        &[0, 0],
        &[false, false],
        &[1],
        &[false],
        vals,
    )
    .unwrap();

    let ctx1 = root.for_task(t1);
    assert!(ctx1.is_consumed_typed(typed_ok));
    assert_eq!(*ctx1.get_typed(typed_ok).unwrap(), 1234u64);
    let err = ctx1.get_typed(typed_wrong).unwrap_err();
    assert!(err.message.contains("type mismatch"));

    let mut reg = DagRegistry::new("typed");
    let task_reg = reg
        .register_id_task("prod", &[], &["val"], &[], |_| |_| Ok(TaskOutputs::new()))
        .unwrap();
    let retained: TypedOutput<u32> = TypedOutput::new(task_reg.output(0));
    reg.retain_typed_output(retained);
    let dag = reg.build().unwrap();
    assert!(dag.retained_ids().contains(&retained.id()));
}

#[test]
fn event_topic_and_typed_symbol_roundtrip() {
    const SCORE: EventTopic<u32> = EventTopic::new("game", "score");
    assert_eq!(SCORE.event(), "game");
    assert_eq!(SCORE.key(), "score");

    let mut reg = DagRegistry::new("");
    let mut mods = DagModules::new();
    mods.define::<RegistryError, _>(&mut reg, "sim", |m| {
        let p = m.register("prod", |_| Ok(output(())))?;
        let c = m.register("cons", |_| Ok(output(())))?;
        m.emit_topic(p, SCORE);
        m.join_topic(c, SCORE);
        Ok(())
    })
    .unwrap();
    let p = reg.task_id("sim/prod").unwrap();
    let c = reg.task_id("sim/cons").unwrap();
    let dag = mods.build(reg).unwrap();
    assert_eq!(dag.dependencies(c), &[p]);

    let mut b = DagBuilder::new();
    let bp = b.add("p", |_| Ok(output(())));
    let bc = b.add("c", |_| Ok(output(())));
    b.emit_topic(bp, SCORE);
    b.join_topic(bc, SCORE);
    let bdag = b.build().unwrap();
    assert_eq!(bdag.dependencies(bc), &[bp]);

    let layout = Arc::new(OutputLayout::new(2, 0));
    let liveness = Arc::new(OutputLiveness::new(vec![false; 2], vec![]));
    let emits = vec![vec![("game".to_string(), "score".to_string())], vec![]];
    let (root, _) = make_ctx(2, layout, liveness, None, emits);
    root.for_task(TaskId::new(0))
        .emit_topic(SCORE, 77u32)
        .unwrap();
    let evs = root.for_task(TaskId::new(1)).events_topic(SCORE).unwrap();
    assert_eq!(evs.len(), 1);
    assert_eq!((evs[0].0, *evs[0].1), (TaskId::new(0), 77u32));

    let mut bus = EventBus::new(4, 4, 2).unwrap();
    bus.begin_step(1);
    let sym: TypedSymbol<String> = bus.intern_typed("dyn/msg").unwrap();
    let forged: TypedSymbol<u64> = TypedSymbol::new(sym.handle());
    assert_eq!(sym.id(), forged.id());
    assert_eq!(sym.generation(), forged.generation());
    bus.publish_typed(sym, TaskId::new(3), "hi".to_string())
        .unwrap();
    bus.publish_typed(sym, TaskId::new(1), "yo".to_string())
        .unwrap();
    let got = bus.read_typed(sym).unwrap();
    let pairs: Vec<(TaskId, &str)> = got.iter().map(|(id, s)| (*id, s.as_str())).collect();
    assert_eq!(pairs, vec![(TaskId::new(1), "yo"), (TaskId::new(3), "hi")]);
    assert!(bus.read_typed(forged).is_err());
}

#[test]
fn resource_lock_scope_name_and_env_key() {
    const GPU_LOCK: ResourceLock = ResourceLock::new("gpu_queue");
    const WORLD_SCOPE: ScopeName = ScopeName::new("world");
    assert_eq!(GPU_LOCK.as_str(), "gpu_queue");
    assert_eq!(GPU_LOCK.to_string(), "gpu_queue");
    assert_eq!(WORLD_SCOPE.as_str(), "world");
    assert_eq!(WORLD_SCOPE.to_string(), "world");

    let mut b = DagBuilder::new();
    let r = b.add_with_locks("reader", &[], &[GPU_LOCK], |_| Ok(output(())));
    let w = b.add_with_locks("writer", &[r], &[GPU_LOCK], |_| Ok(output(())));
    b.set_phase(r, TaskPhase::Prepare);
    b.set_phase(w, TaskPhase::Run);
    b.declare_read_scope(r, WORLD_SCOPE);
    b.declare_write_scope(w, WORLD_SCOPE);
    let dag = b.build().unwrap();
    assert_eq!(dag.dependencies(w), &[r]);

    let mut reg = DagRegistry::new("s");
    let rr = reg
        .register_with_locks("reader", &[], &[GPU_LOCK], |_| Ok(output(())))
        .unwrap();
    let rw = reg
        .register_with_locks("writer", &[], &[GPU_LOCK], |_| Ok(output(())))
        .unwrap();
    reg.set_phase(rr, TaskPhase::Prepare);
    reg.set_phase(rw, TaskPhase::Run);
    reg.declare_read_scope(rr, WORLD_SCOPE);
    reg.declare_write_scope(rw, WORLD_SCOPE);
    assert!(matches!(
        reg.build(),
        Err(RegistryError::Graph(GraphError::ReadWriteConflict { .. }))
    ));

    #[derive(Debug, PartialEq, Eq)]
    struct AppConfig {
        threads: usize,
    }
    const CFG: EnvKey<AppConfig> = EnvKey::new();
    const WRONG: EnvKey<String> = EnvKey::new();

    let layout = Arc::new(OutputLayout::new(1, 0));
    let liveness = Arc::new(OutputLiveness::new(vec![false], vec![]));
    let (root, _) = make_ctx(
        1,
        layout,
        liveness,
        Some(Arc::new(AppConfig { threads: 8 })),
        vec![vec![]],
    );
    assert_eq!(
        root.for_task(TaskId::new(0)).env_key(CFG).unwrap(),
        &AppConfig { threads: 8 }
    );
    assert!(root.for_task(TaskId::new(0)).env_key(WRONG).is_err());

    let (empty_root, _) = make_ctx(
        1,
        Arc::new(OutputLayout::new(1, 0)),
        Arc::new(OutputLiveness::new(vec![false], vec![])),
        None,
        vec![vec![]],
    );
    assert!(empty_root.for_task(TaskId::new(0)).env_key(CFG).is_err());
}

#[test]
fn register_external_op_binds_class_deadline_and_typed_req() {
    struct MatMulOp;
    impl ExternalOp for MatMulOp {
        type Req = (u32, u32);
        type Resp = Vec<f32>;
        const CLASS: DeviceClass = DeviceClass::Gpu;
        const NAME: &'static str = "ml.matmul";
    }
    struct DefaultNameOp;
    impl ExternalOp for DefaultNameOp {
        type Req = u8;
        type Resp = u8;
        const CLASS: DeviceClass = DeviceClass::DiskIo;
    }
    assert_eq!(MatMulOp::NAME, "ml.matmul");
    assert_eq!(DefaultNameOp::NAME, "");

    let mut reg = DagRegistry::new("ml");
    let prep = reg.register("prep", |_| Ok(output(16u32))).unwrap();
    let out: Output<Vec<f32>> = reg
        .register_external_op::<MatMulOp, _>(
            "matmul",
            &[prep],
            &["gpu0"],
            Some(Duration::from_millis(25)),
            |ctx| {
                let n = *ctx.get::<u32>(TaskId::new(0))?;
                Ok((n, n))
            },
        )
        .unwrap();

    let dag = reg.build().unwrap();
    assert_eq!(
        dag.task(out.task()).exec_kind(),
        ExecKind::External(DeviceClass::Gpu)
    );
    assert_eq!(dag.dependencies(out.task()), &[prep]);

    let layout = Arc::new(OutputLayout::new(2, 0));
    let liveness = Arc::new(OutputLiveness::new(vec![true, false], vec![]));
    let (root, store) = make_ctx(2, layout, liveness, None, vec![vec![], vec![]]);
    store
        .write()
        .unwrap()
        .set(OutputSlot::Default(prep), Arc::new(16u32));
    let req =
        (dag.task(out.task()).external_prepare().unwrap())(&root.for_task(out.task())).unwrap();
    assert_eq!(req.class, DeviceClass::Gpu);
    assert_eq!(req.deadline, Some(Duration::from_millis(25)));
    assert_eq!(*req.payload.downcast_ref::<(u32, u32)>().unwrap(), (16, 16));
}

#[test]
fn audit_regressions_take_slot_event_mismatch_module_of_and_oob_dep() {
    // 1. `take` preserves output on type mismatch and when other readers exist.
    let layout = Arc::new(OutputLayout::new(1, 0));
    let liveness = Arc::new(
        OutputLiveness::new(vec![true], vec![])
            .with_sole_consumer(vec![Some(TaskId::new(0))], vec![]),
    );
    let (root, store) = make_ctx(1, layout, liveness, None, vec![vec![]]);
    store
        .write()
        .unwrap()
        .set(OutputSlot::Default(TaskId::new(0)), Arc::new(42u32));
    let ctx = root.for_task(TaskId::new(0));
    assert!(ctx.take::<String>(TaskId::new(0)).is_err());
    let held = ctx.get::<u32>(TaskId::new(0)).unwrap();
    assert!(ctx.take::<u32>(TaskId::new(0)).is_err());
    drop(held);
    assert_eq!(ctx.take::<u32>(TaskId::new(0)).unwrap(), 42u32);

    // 2. `EventBus::read` distinguishes TypeMismatch from UnknownSymbol.
    let mut bus = EventBus::new(4, 4, 1).unwrap();
    let sym = bus.intern("k").unwrap();
    bus.publish(sym, TaskId::new(0), 7u32).unwrap();
    assert_eq!(
        bus.read::<String>(sym),
        Err(EventBusError::TypeMismatch { id: sym.id() })
    );

    // 3. `module_of` strips registry namespace prefix.
    let mut reg = DagRegistry::new("app");
    let mut mods = DagModules::new();
    mods.define::<RegistryError, _>(&mut reg, "physics", |m| {
        let step = m.register("step", |_| Ok(output(1u32)))?;
        assert_eq!(step, TaskId::new(0));
        Ok(())
    })
    .unwrap();
    assert_eq!(reg.module_of(TaskId::new(0)), Some("physics"));

    // 4. Invalid TaskId returns MissingDependency instead of panicking in build().
    let mut b = DagBuilder::new();
    let bad = TaskId::new(99);
    let t = b.add_with_resources("t", &[bad], &[], |_| Ok(output(1u32)));
    b.tag_task(t, &["x"]);
    assert_eq!(
        b.build().unwrap_err(),
        GraphError::MissingDependency {
            task: t,
            dependency: bad,
        }
    );
}

#[test]
fn owned_req_supports_non_sync_and_dyn_external_job_is_single_use() {
    use std::cell::Cell;

    // `Cell<u32>` is `Send + !Sync`; `OwnedReq` must accept it and expose it once.
    let req = OwnedReq::new(Cell::new(77u32));
    assert!(!req.is_taken());
    assert!(format!("{req:?}").contains("taken: false"));
    let taken = req.take().expect("first take succeeds");
    assert_eq!(taken.get(), 77);
    assert!(req.is_taken());
    assert!(format!("{req:?}").contains("taken: true"));
    assert!(req.take().is_none());

    // `ExternalSubmitRequest::owned` accepts `!Sync` payloads.
    let submit = ExternalSubmitRequest::owned(DeviceClass::Gpu, Cell::new(9u32));
    let wrapped = submit
        .payload
        .downcast_ref::<OwnedReq<Cell<u32>>>()
        .unwrap();
    assert_eq!(wrapped.take().unwrap().into_inner(), 9);
    assert!(wrapped.take().is_none());

    // `DynExternalJob::run` succeeds once and reports `external_payload_consumed` afterwards.
    let non_clone = Cell::new(41u32);
    let job = DynExternalJob::new(move || Ok(output(non_clone.into_inner() + 1)));
    assert!(format!("{job:?}").contains("taken: false"));
    let outputs = job.run().expect("first run succeeds");
    assert_eq!(
        *outputs
            .get(DEFAULT_OUTPUT)
            .unwrap()
            .downcast_ref::<u32>()
            .unwrap(),
        42
    );
    assert!(format!("{job:?}").contains("taken: true"));
    let err = job.run().unwrap_err();
    assert_eq!(err.code(), Some("external_payload_consumed"));

    // `ExternalSubmitRequest::closure` and `closure_outputs`.
    let c_req = ExternalSubmitRequest::closure(DeviceClass::DiskIo, || Ok(123u64));
    let c_job = c_req.payload.downcast_ref::<DynExternalJob>().unwrap();
    let c_out = c_job.run().unwrap();
    assert_eq!(
        *c_out
            .get(DEFAULT_OUTPUT)
            .unwrap()
            .downcast_ref::<u64>()
            .unwrap(),
        123
    );

    let co_req = ExternalSubmitRequest::closure_outputs(DeviceClass::NetIo, || {
        Ok(named_output("k", "ok".to_string()))
    });
    let co_job = co_req.payload.downcast_ref::<DynExternalJob>().unwrap();
    let co_out = co_job.run().unwrap();
    assert_eq!(
        co_out
            .get("k")
            .unwrap()
            .downcast_ref::<String>()
            .unwrap()
            .as_str(),
        "ok"
    );
}

#[test]
fn audit2_batch2_ranged_scope_forged_retain_and_shared_data_arc() {
    // 1. Inverted RangedScope stays empty and never overlaps.
    let inv = RangedScope::new("buf", 10, 5);
    let normal = RangedScope::new("buf", 0, 20);
    assert!(!inv.overlaps(&normal));
    assert!(!normal.overlaps(&inv));

    // 2. `retain_id_output` rejects forged producer handles.
    let mut b = DagBuilder::new();
    let a = b.add_id_task("a", &[], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 1u32))
    });
    let c = b.add_id_task("c", &[], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 2u32))
    });
    let forged = OutputHandle::new(c.default.id(), a.task);
    b.retain_id_output(forged);
    assert!(matches!(b.build(), Err(GraphError::MissingOutputId { .. })));

    // 3. `register_data_with_deps` shares one Arc across runs without deep-cloning.
    let mut reg = DagRegistry::new("shared_data");
    let gate = reg.register("gate", |_| Ok(output(1u32))).unwrap();
    let data = reg
        .register_data_with_deps("items", &[gate], vec![10u32, 20, 30])
        .unwrap();
    let dag = reg.build().unwrap();
    assert_eq!(dag.dependencies(data.task()), &[gate]);
    let layout = Arc::new(OutputLayout::new(dag.len(), 0));
    let liveness = Arc::new(OutputLiveness::new(vec![false; dag.len()], vec![]));
    let (root, _) = make_ctx(dag.len(), layout, liveness, None, vec![vec![]; dag.len()]);
    let ctx = root.for_task(data.task());
    let o1 = dag.task(data.task()).run(&ctx).unwrap();
    let o2 = dag.task(data.task()).run(&ctx).unwrap();
    assert!(Arc::ptr_eq(
        o1.get(DEFAULT_OUTPUT).unwrap(),
        o2.get(DEFAULT_OUTPUT).unwrap()
    ));
}

#[test]
fn audit3a_ranged_read_vs_plain_write_and_sparse_spill_and_module_rollback() {
    // 1. P1: ranged_read vs plain_write MUST conflict even when there are no range_writes.
    let mut b = DagBuilder::new();
    let writer = b.add("writer", |_| Ok(output(())));
    let reader = b.add("reader", |_| Ok(output(())));
    b.set_phase(writer, TaskPhase::Run);
    b.set_phase(reader, TaskPhase::Run);
    b.declare_write(writer, "buf");
    b.declare_read_range(reader, "buf", 0, 10);
    assert!(matches!(
        b.build(),
        Err(GraphError::ReadWriteConflict { .. })
    ));

    // 2. Self-cycle resource task reports Cycle instead of MissingProducer.
    let mut b = DagBuilder::new();
    let self_task = b.add_resource_task("self", &["x"], &["x"], &[], |_| Ok(output(())));
    assert!(matches!(
        b.build(),
        Err(GraphError::Cycle { nodes }) if nodes == vec![self_task]
    ));

    // 3. `phase_barriers` links only to nearest preceding non-empty phase.
    let mut b = DagBuilder::new();
    let p0 = b.add("p0", |_| Ok(output(())));
    let p1 = b.add("p1", |_| Ok(output(())));
    let p2 = b.add("p2", |_| Ok(output(())));
    b.set_phase(p0, TaskPhase::Prepare);
    b.set_phase(p1, TaskPhase::Run);
    b.set_phase(p2, TaskPhase::Commit);
    b.enforce_phase_barriers();
    let dag = b.build().unwrap();
    assert_eq!(dag.dependencies(p2), &[p1]);

    // 4. `ShardColumns::partition` sparse flat spill avoids huge bucket allocation.
    let sparse = ShardLayout::new(100_000, 1);
    let cols = ShardColumns::partition(sparse, [(99_999, 1, "b"), (5, 0, "a")]).unwrap();
    assert_eq!(cols.into_ordered_entries(), vec![(0, "a"), (1, "b")]);

    // 5. `ShardParts::try_new` fails cleanly instead of panicking on huge layout.
    assert!(matches!(
        ShardParts::<u32>::try_new(ShardLayout::new(u32::MAX, 1)),
        Err(ShardLayoutError::Overflow)
    ));

    // 6. `validate_and_record_outputs_ref` rejects out-of-bounds task id without panicking.
    let layout = OutputLayout::new(1, 0);
    let store = RwLock::new(OutputStore::new(1, 0));
    assert!(
        validate_and_record_outputs_ref(
            &layout,
            &store,
            TaskId::new(5),
            true,
            &[],
            &[],
            &[0],
            &[false],
            &[],
            &[],
            output(1u32),
        )
        .is_err()
    );

    // 7. `DagModules::define` checkpoint rollback restores earlier task metadata too.
    let mut reg = DagRegistry::new("");
    let root = reg.register("root", |_| Ok(output(1u32))).unwrap();
    let mut mods = DagModules::new();
    let err = mods.define::<RegistryError, _>(&mut reg, "fail", |m| {
        m.tag_task(root, &["dirty"]);
        m.set_priority(root, 9);
        let _child = m.register("child", |_| Ok(output(2u32)))?;
        Err(RegistryError::InvalidGraph("rollback".to_string()))
    });
    assert!(err.is_err());
    assert_eq!(reg.task_count(), 1);
    assert!(reg.module_of(root).is_none());
    let dag = reg.build().unwrap();
    assert!(dag.task_tags()[root.index()].is_empty());
    assert_eq!(dag.priorities()[root.index()], 0);
}

#[test]
fn audit4_module_rollback_clears_duplicate_error_state() {
    let mut reg = DagRegistry::new("");
    let a = reg.register("a", |_| Ok(output(1u32))).unwrap();
    let mut mods = DagModules::new();
    let err = mods.define::<RegistryError, _>(&mut reg, "dup_fail", |m| {
        let _b = m.register_with_deps("b", &[a, a], |_| Ok(output(2u32)))?;
        Err(RegistryError::InvalidGraph("rollback".to_string()))
    });
    assert!(err.is_err());
    assert_eq!(reg.task_count(), 1);
    reg.build()
        .expect("rollback must clear recorded duplicate dep");
}

#[test]
fn audit5_missing_phase_blames_writer_and_oob_beats_duplicate() {
    // 1. MissingPhase must blame the writer task (t1), not earlier read-only t0.
    let mut b = DagBuilder::new();
    let _t0 = b.add("t0", |_| Ok(output(())));
    let t1 = b.add("t1", |_| Ok(output(())));
    b.declare_write(t1, "buf");
    assert_eq!(
        b.build().unwrap_err(),
        GraphError::MissingPhase { task: t1 }
    );

    // 2. Duplicate out-of-bounds dep reports MissingDependency, not DuplicateDependency.
    let mut b = DagBuilder::new();
    let bad = TaskId::new(99);
    let t = b.add_with_resources("t", &[bad, bad], &[], |_| Ok(output(())));
    assert_eq!(
        b.build().unwrap_err(),
        GraphError::MissingDependency {
            task: t,
            dependency: bad,
        }
    );

    // 3. Large resource_inputs fan-in with empty existing dep_outputs deduplicates cleanly.
    let mut b = DagBuilder::new();
    let prod = b.add_resource_task("prod", &[], &["r0"], &[], |_| Ok(output(1u32)));
    let inputs = vec!["r0"; 17];
    let cons = b.add_resource_task("cons", &inputs, &["out"], &[], |_| Ok(output(2u32)));
    let dag = b.build().unwrap();
    assert_eq!(dag.dependencies(cons), &[prod]);
}

#[test]
fn event_bus_same_step_is_noop_and_preempt_reason_priority_order() {
    use shardag_graph::{
        PREEMPT_BIT_CANCELLED, PREEMPT_BIT_COMPUTE, PREEMPT_BIT_HIGHER_PRIORITY,
        PREEMPT_BIT_SHUTDOWN, PREEMPT_BIT_TIMED_OUT, PreemptReason, local_dispatch_active,
    };
    use std::sync::atomic::{AtomicU8, Ordering};

    // 1. begin_step(same_step) is a strict no-op (keeps payloads and quota count).
    let mut bus = EventBus::new(4, 4, 2).unwrap();
    bus.begin_step(1);
    let sym = bus.intern("a").unwrap();
    bus.publish(sym, TaskId::new(0), 7u32).unwrap();
    assert_eq!(bus.new_keys_this_step(), 1);
    bus.begin_step(1);
    assert_eq!(bus.new_keys_this_step(), 1);
    let got: Vec<(TaskId, u32)> = bus
        .read::<u32>(sym)
        .unwrap()
        .into_iter()
        .map(|(t, v)| (t, *v))
        .collect();
    assert_eq!(got, vec![(TaskId::new(0), 7u32)]);

    // 2. PreemptReason precedence and local_dispatch_active suppression scope.
    let flags = Arc::new(AtomicU8::new(0));
    let ctx = TaskContext::new(
        Arc::new(RwLock::new(OutputStore::new(1, 0))),
        Arc::new(Mutex::new(EventStore::new())),
        Arc::new(OutputLayout::new(1, 0)),
        Arc::new(OutputLiveness::new(vec![false], vec![])),
        None,
        Some(Box::new(vec![10u32, 20u32])),
        Arc::clone(&flags),
        None,
        None,
        Arc::new(vec![vec![]]),
    )
    .for_task(TaskId::new(0));
    assert_eq!(ctx.take_owned_input::<String>(), None);
    assert_eq!(ctx.take_owned_input::<Vec<u32>>(), Some(vec![10u32, 20u32]));
    assert_eq!(ctx.take_owned_input::<Vec<u32>>(), None);
    assert_eq!(ctx.preempt_reason(), None);
    assert_eq!(ctx.check_preempt(), Ok(()));

    flags.store(PREEMPT_BIT_COMPUTE, Ordering::Release);
    assert_eq!(ctx.preempt_reason(), Some(PreemptReason::Compute));
    {
        let _guard = LocalDispatchGuard::enter();
        assert!(local_dispatch_active());
        assert_eq!(ctx.preempt_reason(), None);
        flags.fetch_or(PREEMPT_BIT_HIGHER_PRIORITY, Ordering::Release);
        assert_eq!(ctx.preempt_reason(), Some(PreemptReason::HigherPriority));
        flags.fetch_or(PREEMPT_BIT_CANCELLED, Ordering::Release);
        assert_eq!(ctx.preempt_reason(), Some(PreemptReason::Cancelled));
        assert!(ctx.cancelled());
        flags.fetch_or(PREEMPT_BIT_TIMED_OUT, Ordering::Release);
        assert_eq!(ctx.preempt_reason(), Some(PreemptReason::TimedOut));
        flags.fetch_or(PREEMPT_BIT_SHUTDOWN, Ordering::Release);
        assert_eq!(ctx.preempt_reason(), Some(PreemptReason::Shutdown));
    }
    assert!(!local_dispatch_active());
    assert_eq!(PreemptReason::Shutdown.to_string(), "runner shutting down");
    let task_err: TaskError = PreemptReason::TimedOut.into();
    assert_eq!(task_err.code(), Some("preempt_timed_out"));
}

#[test]
#[allow(clippy::arc_with_non_send_sync)]
fn partition_input_variants_accept_non_static_and_length_mismatch_error_is_distinct() {
    use shardag_graph::{DagRegistry, ShardColumns, ShardLayout, ShardLayoutError};
    use std::cell::Cell;
    use std::marker::PhantomData;

    // Non-Send, non-Sync, non-'static wrapper works for `partition_input` and `partition_input_arc`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct LocalRef<'a>(u32, PhantomData<&'a Cell<u32>>);

    let marker = Cell::new(0u32);
    let owned = vec![LocalRef(1, PhantomData), LocalRef(2, PhantomData)];
    let _ = &marker;
    let cols = DagRegistry::partition_input(owned).expect("partition_input");
    assert_eq!(cols.len(), 2);

    let uniq = Arc::new(vec![LocalRef(3, PhantomData), LocalRef(4, PhantomData)]);
    let cols_uniq = DagRegistry::partition_input_arc(uniq).expect("unique arc move");
    assert_eq!(cols_uniq.len(), 2);

    let shared = Arc::new(vec![LocalRef(5, PhantomData), LocalRef(6, PhantomData)]);
    let _keep = Arc::clone(&shared);
    let cols_shared = DagRegistry::partition_input_arc(shared).expect("shared arc clone");
    assert_eq!(cols_shared.len(), 2);

    // Distinct `ShardLayoutError::LengthMismatch` formatting check.
    let err = ShardLayoutError::LengthMismatch {
        len: 3,
        expected: 5,
    };
    assert_eq!(
        err.to_string(),
        "input length 3 does not match layout total 5"
    );
    let _ = (
        ShardColumns::<u32>::new(ShardLayout::auto_shards(0, 1)),
        err,
    );
}

#[test]
fn dag_modules_define_panic_rolls_back_and_clears_undo_logs() {
    use shardag_graph::{DagModules, DagRegistry};

    let mut reg = DagRegistry::new("panic_mod");
    let _a = reg.register("a", |_| Ok(output(1u32))).unwrap();
    let mut mods = DagModules::new();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        mods.define::<shardag_graph::RegistryError, _>(&mut reg, "broken", |m| {
            let _partial = m.register("partial", |_| Ok(output(2u32)))?;
            panic!("boom inside module define");
        })
    }));
    assert!(panicked.is_err());
    assert_eq!(reg.task_count(), 1);
    assert!(reg.task_id("a").is_some());
    assert!(reg.task_id("broken/partial").is_none());
    assert_eq!(mods.module_names().count(), 0);
}
