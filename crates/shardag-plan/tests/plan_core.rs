use std::sync::Arc;

use shardag_graph::{
    DEFAULT_OUTPUT, DagBuilder, DagRegistry, DeviceClass, ExecKind, ExternalSubmitRequest,
    ResourceId, TaskOutputs, TaskPhase, output,
};
use shardag_plan::{
    CompileRegistryExt, CompiledDag, DynamicError, DynamicGraphs, GraphKey, compile_registry,
};

#[test]
fn compile_computes_levels_priorities_liveness_and_diagnostics() {
    let mut b = DagBuilder::new();
    b.set_auto_priority(true);
    let a = b.add_with_resources("A", &[], &["res_b", "res_a"], |_| Ok(output(1u32)));
    let d = b.add("D", |_| {
        Ok(TaskOutputs::new().with("keep", 2u32).with("drop", 3u32))
    });
    let mid = b.add_with_output_deps(
        "Mid",
        &[(a, DEFAULT_OUTPUT), (d, "keep")],
        &["res_a"],
        |_| Ok(output(4u32)),
    );
    let leaf = b.add_with_deps("Leaf", &[mid], |_| Ok(output(5u32)));
    b.retain_output(d, "drop");
    b.set_priority(leaf, 99);
    b.emit_event(a, "ev", "k");
    b.join_event(leaf, "ev", "k");
    b.set_phase(a, TaskPhase::Prepare);
    b.set_phase(d, TaskPhase::Prepare);
    b.set_phase(mid, TaskPhase::Run);
    b.set_phase(leaf, TaskPhase::Commit);
    b.enforce_phase_barriers();

    let dag = b.build().unwrap();
    let compiled = CompiledDag::compile(&dag);
    let plan = compiled.plan();

    assert_eq!(compiled.len(), 4);
    assert!(!compiled.is_empty());
    assert!(!compiled.has_external());
    assert!(!plan.has_external());
    assert_eq!(compiled.external_task_count(), 0);
    assert_eq!(compiled.levels(), &[vec![a, d], vec![mid], vec![leaf]]);
    assert_eq!(plan.initial_ready(), &[a, d]);
    assert_eq!(plan.successors()[a.index()], vec![mid, leaf]);
    assert_eq!(compiled.bottom_level(a), 3);
    assert_eq!(compiled.bottom_level(mid), 2);
    assert_eq!(compiled.bottom_level(leaf), 1);
    assert_eq!(compiled.scheduler_priority(a), 3);
    assert_eq!(compiled.scheduler_priority(leaf), 99);
    assert_eq!(compiled.resource_names(), &["res_a", "res_b"]);
    assert_eq!(
        compiled.task_resources(a),
        &[ResourceId::new(0), ResourceId::new(1)]
    );
    assert_eq!(compiled.task_resources(mid), &[ResourceId::new(0)]);
    assert_eq!(compiled.consumer_count(a, DEFAULT_OUTPUT), 1);
    assert_eq!(compiled.consumer_count(d, "keep"), 1);
    assert_eq!(compiled.consumer_count(d, "drop"), 0);
    assert!(compiled.output_is_consumed(d, "drop")); // retained
    assert!(compiled.output_key(d, "keep").is_some());
    assert!(compiled.phase_barriers());
    assert_eq!(plan.task_ids().get("Mid"), Some(&mid));
    assert_eq!(
        plan.event_emits()[a.index()],
        vec![("ev".to_string(), "k".to_string())]
    );

    let diag = compiled.diagnostics();
    assert_eq!(diag.critical_path, 3);
    assert_eq!(diag.max_ready_width, 2);
    assert_eq!(diag.event_edges, 1);
    assert_eq!(diag.phase_counts, [2, 0, 1, 1, 0]);
    assert_eq!(diag.external_tasks, 0);
}

#[test]
fn compile_tracks_heterogeneous_external_nodes() {
    let mut reg = DagRegistry::new("hetero");
    let cpu = reg.register("prep", |_| Ok(output(1u32))).unwrap();
    let gpu = reg
        .register_external("gpu", DeviceClass::Gpu, &[cpu], |_| {
            Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(1u32)))
        })
        .unwrap();
    let _apply = reg
        .register_with_deps("apply", &[gpu], |_| Ok(output(2u32)))
        .unwrap();

    let compiled = compile_registry(reg).unwrap();
    assert!(compiled.has_external());
    assert!(compiled.plan().has_external());
    assert_eq!(compiled.external_task_count(), 1);
    assert_eq!(compiled.diagnostics().external_tasks, 1);
    assert_eq!(compiled.task_exec_kind(cpu), ExecKind::Cpu);
    assert!(!compiled.is_external(cpu));
    assert_eq!(
        compiled.task_exec_kind(gpu),
        ExecKind::External(DeviceClass::Gpu)
    );
    assert!(compiled.is_external(gpu));
}

#[test]
fn compile_registry_ext_works_and_counts_id_consumers() {
    let mut reg = DagRegistry::new("");
    let p = reg
        .register_id_task("prod", &[], &["out1", "out2"], &[], |r| {
            let out1 = r.output(0).id();
            move |_| Ok(TaskOutputs::new().with_id(out1, 1u32))
        })
        .unwrap();
    let _c = reg
        .register_id_task("cons", &[p.output(0)], &[], &[], |_| {
            |_| Ok(TaskOutputs::new())
        })
        .unwrap();

    let compiled = reg.compile().unwrap();
    assert_eq!(compiled.consumer_count_id(p.output(0).id()), 1);
    assert_eq!(compiled.consumer_count_id(p.output(1).id()), 0);
}

#[test]
fn dynamic_graphs_enforce_boundary_cache_conflict_quota_and_generations() {
    let mut b1 = DagBuilder::new();
    b1.add("t1", |_| Ok(output(1u32)));
    let g1 = Arc::new(CompiledDag::compile(&b1.build().unwrap()));

    let mut b2 = DagBuilder::new();
    b2.add("t2", |_| Ok(output(2u32)));
    let g2 = Arc::new(CompiledDag::compile(&b2.build().unwrap()));

    let mut dyn_graphs = DynamicGraphs::new(2, 1).unwrap();
    dyn_graphs.begin_step(1);
    let kz = GraphKey::new("mod/z");
    let ka = GraphKey::new("mod/a");

    // Register out of order; quota=1 must activate `mod/a` before `mod/z`.
    assert_eq!(
        dyn_graphs.register(kz.clone(), Arc::clone(&g1), 1).unwrap(),
        None
    );
    assert_eq!(
        dyn_graphs.register(ka.clone(), Arc::clone(&g2), 1).unwrap(),
        None
    );
    assert_eq!(dyn_graphs.pending_count(), 2);

    // Pending duplicate key conflicts.
    assert_eq!(
        dyn_graphs.register(ka.clone(), Arc::clone(&g2), 1),
        Err(DynamicError::KeyConflict { key: ka.clone() })
    );
    // Limit reached because live + pending == 2.
    assert_eq!(
        dyn_graphs.register(GraphKey::new("mod/overflow"), Arc::clone(&g1), 1),
        Err(DynamicError::GraphLimitReached { limit: 2 })
    );

    let act1 = dyn_graphs.activate_due();
    assert_eq!(act1.len(), 1);
    assert_eq!(act1[0].0, ka);
    let ha = act1[0].1;
    assert_eq!(dyn_graphs.deferred(), 1);
    assert_eq!(dyn_graphs.handle_for(&ka), Some(ha));
    assert!(Arc::ptr_eq(dyn_graphs.get(ha).unwrap(), &g2));

    // Cache hit returns the exact handle; mismatched template errors.
    assert_eq!(
        dyn_graphs.register(ka.clone(), Arc::clone(&g2), 1).unwrap(),
        Some(ha)
    );
    assert_eq!(
        dyn_graphs.register(ka.clone(), Arc::clone(&g1), 1),
        Err(DynamicError::KeyConflict { key: ka.clone() })
    );

    // Outside step boundary mutations are rejected.
    dyn_graphs.end_boundary();
    assert_eq!(
        dyn_graphs.register(GraphKey::new("mod/bad"), Arc::clone(&g1), 2),
        Err(DynamicError::NotAtStepBoundary)
    );
    assert_eq!(dyn_graphs.release(ha), Err(DynamicError::NotAtStepBoundary));

    // Advance to step 2: activate deferred `mod/z` and release `mod/a`.
    dyn_graphs.begin_step(2);
    let act2 = dyn_graphs.activate_due();
    assert_eq!(act2.len(), 1);
    assert_eq!(act2[0].0, kz);
    let hz = act2[0].1;
    assert!(Arc::ptr_eq(dyn_graphs.get(hz).unwrap(), &g1));

    dyn_graphs.release(ha).unwrap();
    assert_eq!(
        dyn_graphs.get(ha).err(),
        Some(DynamicError::GraphClosed {
            id: ha.id(),
            generation: ha.generation(),
        })
    );
    assert_eq!(dyn_graphs.live_count(), 1);

    // Re-registering under freed slot bumps generation; per-step quota is
    // already spent in step 2, so activation waits until step 3.
    assert_eq!(
        dyn_graphs.register(ka.clone(), Arc::clone(&g2), 2).unwrap(),
        None
    );
    assert!(dyn_graphs.activate_due().is_empty());
    dyn_graphs.begin_step(3);
    let act3 = dyn_graphs.activate_due();
    let ha2 = act3[0].1;
    assert_eq!(ha2.id(), ha.id());
    assert_ne!(ha2.generation(), ha.generation());
    assert!(matches!(
        dyn_graphs.get(ha),
        Err(DynamicError::GraphClosed { .. })
    ));
    assert!(Arc::ptr_eq(dyn_graphs.get(ha2).unwrap(), &g2));
}

#[test]
fn from_dag_owned_matches_compile_and_exposes_precomputed_metadata() {
    let mut b = DagBuilder::new();
    b.set_auto_priority(true);
    let a = b.add_with_resources("A", &[], &["r2", "r1"], |_| Ok(output(1u32)));
    let c = b.add_with_skip("C", &[a], |_| Ok(output(2u32)), |_| false, || output(0u32));
    b.emit_event(a, "ev", "k");
    b.join_event(c, "ev", "k");

    let dag = b.build().unwrap();
    let borrowed = CompiledDag::compile(&dag);
    let owned = CompiledDag::from_dag_owned(dag);

    assert_eq!(owned.diagnostics(), borrowed.diagnostics());
    assert_eq!(owned.levels(), borrowed.levels());
    assert_eq!(owned.resource_names(), borrowed.resource_names());
    assert_eq!(owned.task_resources(a), borrowed.task_resources(a));
    assert_eq!(owned.plan().priorities(), borrowed.plan().priorities());
    assert_eq!(
        owned.plan().priorities_arc().as_slice(),
        borrowed.plan().priorities()
    );
    assert_eq!(owned.plan().event_emits(), borrowed.plan().event_emits());
    assert_eq!(
        owned.plan().event_emits_arc().as_slice(),
        borrowed.plan().event_emits()
    );
    assert_eq!(owned.plan().initial_indegree(), &[0, 1]);
    assert!(owned.plan().has_events());
    assert!(owned.plan().has_skip_policies());
}

#[test]
fn phase2_dynamic_limits_deferred_counting_and_id_output_edges() {
    assert!(matches!(
        DynamicGraphs::new(4, 0),
        Err(DynamicError::InvalidLimit { max_graphs: 0 })
    ));

    let mut b = DagBuilder::new();
    let a = b.add_id_task("a", &[], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 1u32))
    });
    b.add_id_task("c", &[a.default], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 2u32))
    });
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));
    assert_eq!(compiled.diagnostics().output_edges, 1);

    let mut dg = DynamicGraphs::new(8, 1).unwrap();
    dg.begin_step(1);
    dg.register(GraphKey::new("g1"), Arc::clone(&compiled), 1)
        .unwrap();
    dg.register(GraphKey::new("g2"), Arc::clone(&compiled), 1)
        .unwrap();
    assert_eq!(dg.activate_due().len(), 1);
    assert_eq!(dg.deferred(), 1);

    // Registering another due graph in the same step and re-activating counts it once.
    dg.register(GraphKey::new("g3"), Arc::clone(&compiled), 1)
        .unwrap();
    assert!(dg.activate_due().is_empty());
    assert_eq!(dg.deferred(), 2);

    dg.end_boundary();
    assert!(matches!(
        dg.try_activate_due(),
        Err(DynamicError::NotAtStepBoundary)
    ));
}

#[test]
fn dynamic_graphs_respect_activation_step_and_key_order_with_quota() {
    let mut b = DagBuilder::new();
    b.add("t", |_| Ok(output(1u32)));
    let g = Arc::new(CompiledDag::from_dag_owned(b.build().unwrap()));

    let mut dg = DynamicGraphs::new(4, 1).unwrap();
    dg.begin_step(1);
    dg.register(GraphKey::new("step1/b"), Arc::clone(&g), 1)
        .unwrap();
    dg.register(GraphKey::new("step2/a"), Arc::clone(&g), 2)
        .unwrap();
    dg.register(GraphKey::new("step1/a"), Arc::clone(&g), 1)
        .unwrap();
    dg.register(GraphKey::new("step0/z"), Arc::clone(&g), 0)
        .unwrap();

    // Due at step 1: step0/z, step1/a, step1/b; quota=1 activates step0/z, defers 2.
    let act1 = dg.activate_due();
    assert_eq!(act1.len(), 1);
    assert_eq!(act1[0].0.as_str(), "step0/z");
    assert_eq!(dg.deferred(), 2);
    assert_eq!(dg.pending_count(), 3);
    assert_eq!(dg.live_count(), 1);

    // Step 2: due order is step1/a, step1/b, step2/a; quota=1 activates step1/a, defers 2.
    dg.begin_step(2);
    let act2 = dyn_graphs_activate(&mut dg);
    assert_eq!(act2[0].0.as_str(), "step1/a");
    assert_eq!(dg.deferred(), 4);
    assert_eq!(dg.pending_count(), 2);
    assert_eq!(dg.live_count(), 2);
}

fn dyn_graphs_activate(dg: &mut DynamicGraphs) -> Vec<(GraphKey, shardag_plan::GraphHandle)> {
    dg.activate_due()
}

#[test]
fn default_output_aliased_via_dep_outputs_and_id_deps_counts_one_consumer() {
    let mut b = DagBuilder::new();
    let prod = b.add_id_task("prod", &[], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 99u32))
    });
    let mut cons_reg = b.add_id_task("cons", &[prod.default], &[], &[], |reg| {
        let out = reg.default;
        move |_| Ok(TaskOutputs::new().with_id(out.id(), 1u32))
    });
    // Add the same producer's default output via named output dep too.
    b.add_output_dependency(cons_reg.task, prod.task, shardag_graph::DEFAULT_OUTPUT);
    let _ = cons_reg.outputs.len();
    cons_reg.output_names.clear();
    let compiled = CompiledDag::compile(&b.build().unwrap());
    assert_eq!(
        compiled.plan().default_consumer_counts()[prod.task.index()],
        1
    );
    assert!(
        compiled
            .plan()
            .liveness()
            .is_sole_consumer(shardag_graph::OutputSlot::Default(prod.task), cons_reg.task)
    );
}

#[test]
fn audit4_dynamic_graphs_rejects_invalid_registration_limits() {
    use shardag_plan::DynamicError;

    assert!(matches!(
        DynamicGraphs::new(4, 0),
        Err(DynamicError::InvalidLimit { .. })
    ));
    assert!(matches!(
        DynamicGraphs::new(4, (u32::MAX as usize) + 1),
        Err(DynamicError::InvalidLimit { .. })
    ));
}
