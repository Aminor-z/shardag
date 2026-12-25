use std::sync::{Arc, Mutex};

use shardag_exec::{DagRunner, OrderShim, RunOptions};
use shardag_graph::{
    DagBuilder, GraphError, RangePlan, TaskAccess, TaskContext, TaskError, TaskOutputs, TaskPhase,
    output,
};
use shardag_plan::CompiledDag;

fn log_task(
    log: &Arc<Mutex<Vec<&'static str>>>,
    name: &'static str,
) -> impl Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static {
    let log = Arc::clone(log);
    move |_| {
        log.lock().unwrap().push(name);
        Ok(output(0u32))
    }
}

#[test]
fn phase_barriers_order_prepare_arbitrate_run_commit() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut builder = DagBuilder::new();
    let prepare = builder.add("prepare", log_task(&log, "prepare"));
    let arbitrate = builder.add("arbitrate", log_task(&log, "arbitrate"));
    let run = builder.add("run", log_task(&log, "run"));
    let commit = builder.add("commit", log_task(&log, "commit"));
    builder.set_phase(prepare, TaskPhase::Prepare);
    builder.set_phase(arbitrate, TaskPhase::Arbitrate);
    builder.set_phase(run, TaskPhase::Run);
    builder.set_phase(commit, TaskPhase::Commit);
    builder.enforce_phase_barriers();

    let dag = builder.build().unwrap();
    assert!(dag.phase_barriers());
    assert_eq!(dag.task_phase(prepare), Some(TaskPhase::Prepare));
    assert_eq!(dag.task_phase(commit), Some(TaskPhase::Commit));
    assert_eq!(dag.dependencies(arbitrate), &[prepare]);
    assert_eq!(dag.dependencies(run), &[arbitrate]);
    assert_eq!(dag.dependencies(commit), &[run]);
    assert!(dag.dependency_outputs(commit).is_empty());

    let compiled = CompiledDag::compile(&dag);
    assert!(compiled.phase_barriers());
    assert_eq!(compiled.task_phase(run), Some(TaskPhase::Run));
    assert_eq!(compiled.diagnostics().phase_counts, [1, 1, 1, 1, 0]);

    let runner = DagRunner::new(4).unwrap();
    let report = runner.run_compiled(&compiled).unwrap();
    assert!(report.failures().is_empty());
    assert_eq!(
        *log.lock().unwrap(),
        ["prepare", "arbitrate", "run", "commit"]
    );
}

#[test]
fn explicit_dependency_must_not_go_backwards_in_phases() {
    let mut builder = DagBuilder::new();
    let run = builder.add("run", |_| Ok(output(1u32)));
    let prepare = builder.add_with_deps("prepare", &[run], |_| Ok(output(2u32)));
    builder.set_phase(run, TaskPhase::Run);
    builder.set_phase(prepare, TaskPhase::Prepare);

    assert_eq!(
        builder.build().err(),
        Some(GraphError::PhaseOrder {
            task: prepare,
            task_phase: TaskPhase::Prepare,
            dependency: run,
            dependency_phase: TaskPhase::Run,
        })
    );
}

#[test]
fn phase_graph_requires_every_task_to_declare_a_phase() {
    let mut builder = DagBuilder::new();
    let prepare = builder.add("prepare", |_| Ok(output(1u32)));
    let run = builder.add("run", |_| Ok(output(2u32)));
    builder.set_phase(prepare, TaskPhase::Prepare);

    assert_eq!(
        builder.build().err(),
        Some(GraphError::MissingPhase { task: run })
    );
}

#[test]
fn phase_graph_allows_at_most_one_commit_sink() {
    let mut builder = DagBuilder::new();
    let first = builder.add("commit_a", |_| Ok(output(1u32)));
    let second = builder.add("commit_b", |_| Ok(output(2u32)));
    builder.set_phase(first, TaskPhase::Commit);
    builder.set_phase(second, TaskPhase::Commit);

    assert_eq!(
        builder.build().err(),
        Some(GraphError::MultipleCommitSinks { first, second })
    );
}

#[test]
fn read_only_phases_cannot_declare_writes() {
    let mut builder = DagBuilder::new();
    let prepare = builder.add("prepare", |_| Ok(output(1u32)));
    builder.set_phase(prepare, TaskPhase::Prepare);
    builder.declare_write(prepare, "block:0");

    assert_eq!(
        builder.build().err(),
        Some(GraphError::ReadOnlyPhaseWrite {
            task: prepare,
            phase: TaskPhase::Prepare,
            scope: "block:0".to_string(),
        })
    );
}

#[test]
fn concurrent_run_writes_to_the_same_scope_are_rejected() {
    let mut builder = DagBuilder::new();
    let first = builder.add("run_a", |_| Ok(output(1u32)));
    let second = builder.add("run_b", |_| Ok(output(2u32)));
    builder.set_phase(first, TaskPhase::Run);
    builder.set_phase(second, TaskPhase::Run);
    builder.declare_write(first, "block:0");
    builder.declare_write(second, "block:0");

    assert_eq!(
        builder.build().err(),
        Some(GraphError::WriteConflict {
            first,
            second,
            scope: "block:0".to_string(),
        })
    );
}

#[test]
fn ordered_run_writes_to_the_same_scope_are_allowed() {
    let mut builder = DagBuilder::new();
    let first = builder.add("run_a", |_| Ok(output(1u32)));
    let second = builder.add_with_deps("run_b", &[first], |_| Ok(output(2u32)));
    builder.set_phase(first, TaskPhase::Run);
    builder.set_phase(second, TaskPhase::Run);
    builder.declare_write(first, "block:0");
    builder.declare_write(second, "block:0");

    let dag = builder.build().unwrap();
    assert_eq!(dag.writes(first)[0].key(), "block:0");
    assert_eq!(
        CompiledDag::compile(&dag).writes(second)[0].key(),
        "block:0"
    );
}

#[test]
fn unordered_read_and_write_on_the_same_scope_is_rejected() {
    let mut builder = DagBuilder::new();
    let reader = builder.add("reader", |_| Ok(output(1u32)));
    let writer = builder.add("writer", |_| Ok(output(2u32)));
    builder.set_phase(reader, TaskPhase::Prepare);
    builder.set_phase(writer, TaskPhase::Run);
    builder.declare_read(reader, "block:0");
    builder.declare_write(writer, "block:0");

    assert_eq!(
        builder.build().err(),
        Some(GraphError::ReadWriteConflict {
            reader,
            writer,
            scope: "block:0".to_string(),
        })
    );
}

#[test]
fn read_and_write_are_allowed_when_barriers_order_them() {
    let mut builder = DagBuilder::new();
    let reader = builder.add("reader", |_| Ok(output(1u32)));
    let writer = builder.add("writer", |_| Ok(output(2u32)));
    builder.set_phase(reader, TaskPhase::Prepare);
    builder.set_phase(writer, TaskPhase::Run);
    builder.declare_read(reader, "block:0");
    builder.declare_write(writer, "block:0");
    builder.enforce_phase_barriers();

    let dag = builder.build().unwrap();
    assert_eq!(dag.reads(reader), ["block:0"]);
    assert_eq!(dag.writes(writer)[0].key(), "block:0");
}

#[test]
fn concurrent_readers_of_the_same_scope_are_allowed() {
    let mut builder = DagBuilder::new();
    let first = builder.add("first", |_| Ok(output(1u32)));
    let second = builder.add("second", |_| Ok(output(2u32)));
    builder.set_phase(first, TaskPhase::Prepare);
    builder.set_phase(second, TaskPhase::Prepare);
    builder.declare_read(first, "block:0");
    builder.declare_read(second, "block:0");

    let dag = builder.build().unwrap();
    assert_eq!(dag.reads(first), ["block:0"]);
    assert_eq!(dag.reads(second), ["block:0"]);
}

#[test]
fn legacy_graphs_without_phases_keep_working() {
    let mut builder = DagBuilder::new();
    let a = builder.add("a", |_| Ok(output(1u32)));
    let b = builder.add_with_deps("b", &[a], move |ctx| Ok(output(*ctx.get::<u32>(a)? + 1)));
    let dag = builder.build().unwrap();
    assert_eq!(dag.task_phase(a), None);
    assert_eq!(dag.task_phase(b), None);
    assert!(!dag.phase_barriers());
    assert_eq!(
        CompiledDag::compile(&dag).diagnostics().phase_counts,
        [0; 5]
    );
}

#[test]
fn phase_access_is_explicit() {
    assert_eq!(TaskPhase::Prepare.access(), TaskAccess::ReadOnly);
    assert_eq!(TaskPhase::Arbitrate.access(), TaskAccess::ReadOnly);
    assert_eq!(TaskPhase::Run.access(), TaskAccess::StagedWrite);
    assert_eq!(TaskPhase::Commit.access(), TaskAccess::AuthoritativeWrite);
}

#[test]
fn phase_barriers_preserve_deterministic_completion_order_under_order_shim() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut builder = DagBuilder::new();
    let prepare = builder.add("prepare", log_task(&log, "prepare"));
    let arbitrate = builder.add("arbitrate", log_task(&log, "arbitrate"));
    let run = builder.add("run", log_task(&log, "run"));
    let commit = builder.add("commit", log_task(&log, "commit"));
    builder.set_phase(prepare, TaskPhase::Prepare);
    builder.set_phase(arbitrate, TaskPhase::Arbitrate);
    builder.set_phase(run, TaskPhase::Run);
    builder.set_phase(commit, TaskPhase::Commit);
    builder.enforce_phase_barriers();
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let runner = DagRunner::new(8).unwrap();

    let shim = OrderShim {
        seed: 0x5eed,
        delay_mask: u64::MAX,
    };
    let options = RunOptions {
        order_shim: Some(shim),
        ..RunOptions::default()
    };
    let report = runner.run_compiled_with(&compiled, options).unwrap();
    assert!(report.failures().is_empty());
    assert_eq!(
        *log.lock().unwrap(),
        ["prepare", "arbitrate", "run", "commit"]
    );
}

#[test]
fn conflict_phase_barriers_only_link_shared_scopes() {
    let mut builder = DagBuilder::new();
    let prepare = builder.add("prepare", |_| Ok(output(0u32)));
    let run_a = builder.add("run-a", |_| Ok(output(1u32)));
    let run_b = builder.add("run-b", |_| Ok(output(2u32)));
    let run_unrelated = builder.add("run-unrelated", |_| Ok(output(3u32)));
    let commit = builder.add("commit", |_| Ok(output(4u32)));
    builder.set_phase(prepare, TaskPhase::Prepare);
    builder.set_phase(run_a, TaskPhase::Run);
    builder.set_phase(run_b, TaskPhase::Run);
    builder.set_phase(run_unrelated, TaskPhase::Run);
    builder.set_phase(commit, TaskPhase::Commit);
    builder.declare_write(run_a, "domain:a");
    builder.declare_write(run_b, "domain:b");
    builder.declare_read(commit, "domain:a");
    builder.declare_read(commit, "domain:b");
    builder.enforce_conflict_phase_barriers();

    let dag = builder.build().unwrap();
    assert!(!dag.phase_barriers());
    assert!(dag.conflict_phase_barriers());
    assert!(dag.dependencies(commit).contains(&run_a));
    assert!(dag.dependencies(commit).contains(&run_b));
    assert!(!dag.dependencies(commit).contains(&prepare));
    assert!(!dag.dependencies(commit).contains(&run_unrelated));
    let _ = CompiledDag::compile(&dag);
}

#[test]
fn disjoint_ranged_writes_can_run_concurrently() {
    let mut builder = DagBuilder::new();
    let first = builder.add("first", |_| Ok(output(1u32)));
    let second = builder.add("second", |_| Ok(output(2u32)));
    builder.set_phase(first, TaskPhase::Run);
    builder.set_phase(second, TaskPhase::Run);
    builder.declare_write_range(first, "entity", 0, 100_000);
    builder.declare_write_range(second, "entity", 100_000, 200_000);

    let dag = builder.build().expect("disjoint ranges must compile");
    assert_eq!(dag.range_writes(first)[0].start(), 0);
    assert_eq!(dag.range_writes(second)[0].end(), 200_000);
}

#[test]
fn overlapping_or_whole_ranged_writes_are_rejected() {
    let mut builder = DagBuilder::new();
    let first = builder.add("first", |_| Ok(output(1u32)));
    let second = builder.add("second", |_| Ok(output(2u32)));
    builder.set_phase(first, TaskPhase::Run);
    builder.set_phase(second, TaskPhase::Run);
    builder.declare_write_range(first, "entity", 0, 150_000);
    builder.declare_write_range(second, "entity", 100_000, 200_000);
    assert!(matches!(
        builder.build().unwrap_err(),
        GraphError::WriteConflict { .. }
    ));

    let mut builder = DagBuilder::new();
    let whole = builder.add("whole", |_| Ok(output(1u32)));
    let ranged = builder.add("ranged", |_| Ok(output(2u32)));
    builder.set_phase(whole, TaskPhase::Run);
    builder.set_phase(ranged, TaskPhase::Run);
    builder.declare_write(whole, "entity");
    builder.declare_write_range(ranged, "entity", 0, 100);
    assert!(matches!(
        builder.build().unwrap_err(),
        GraphError::WriteConflict { .. }
    ));
}

#[test]
fn ranged_read_write_conflicts_follow_overlap() {
    let mut builder = DagBuilder::new();
    let reader = builder.add("reader", |_| Ok(output(1u32)));
    let writer = builder.add("writer", |_| Ok(output(2u32)));
    builder.set_phase(reader, TaskPhase::Run);
    builder.set_phase(writer, TaskPhase::Run);
    builder.declare_read_range(reader, "entity", 0, 50);
    builder.declare_write_range(writer, "entity", 50, 100);
    builder
        .build()
        .expect("disjoint read/write ranges must compile");

    let mut builder = DagBuilder::new();
    let reader = builder.add("reader", |_| Ok(output(1u32)));
    let writer = builder.add("writer", |_| Ok(output(2u32)));
    builder.set_phase(reader, TaskPhase::Run);
    builder.set_phase(writer, TaskPhase::Run);
    builder.declare_read_range(reader, "entity", 0, 60);
    builder.declare_write_range(writer, "entity", 50, 100);
    assert!(matches!(
        builder.build().unwrap_err(),
        GraphError::ReadWriteConflict { .. }
    ));
}

#[test]
fn ranged_writes_are_forbidden_in_read_only_phases() {
    let mut builder = DagBuilder::new();
    let prepare = builder.add("prepare", |_| Ok(output(1u32)));
    builder.set_phase(prepare, TaskPhase::Prepare);
    builder.declare_write_range(prepare, "entity", 0, 100);
    assert!(matches!(
        builder.build().unwrap_err(),
        GraphError::ReadOnlyPhaseWrite { .. }
    ));
}

#[test]
fn range_plan_derives_active_shards_from_total_and_worker_budget() {
    let plan = RangePlan::new(100, 64, 8);
    assert_eq!(plan.total(), 100);
    assert_eq!(plan.active_shards(), 25);
    assert!(plan.is_active(24));
    assert!(!plan.is_active(25));
    assert_eq!(plan.ranges().len(), 25);

    let empty = RangePlan::new(0, 8, 8);
    assert_eq!(empty.active_shards(), 0);
    assert!(!empty.is_active(0));
}
