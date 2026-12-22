//! Ordered merge and shared-claimer execution for stage task groups.

use std::sync::Arc;

use shardag_exec::{CompiledGraph, DagRunner};
use shardag_graph::{
    DagRegistry, DataKey, RegistryError, ShardClaimer, ShardColumns, ShardLayout, ShardPart,
    TaskError,
};
use shardag_plan::CompileRegistryExt;

#[test]
fn sharded_task_groups_share_one_data_product() {
    let mut registry = DagRegistry::new("");
    let data = registry
        .register_data("shared.columns", [1u32, 2, 3, 4])
        .expect("register data");

    let sum = registry
        .register_task("shared.sum", data, |_ctx, view| {
            Ok(vec![view.values().iter().sum::<u32>()])
        })
        .expect("register sum");
    let doubled = registry
        .register_task("shared.doubled", data, |_ctx, view| {
            Ok(view
                .values()
                .iter()
                .map(|value| value * 2)
                .collect::<Vec<_>>())
        })
        .expect("register doubled");

    let compiled = registry.compile().expect("shared graph compiles");
    let report = DagRunner::new(4)
        .expect("runner")
        .run_compiled(&compiled)
        .expect("shared graph runs");

    assert!(report.released_outputs >= 1);
    assert_eq!(
        *report.get::<Vec<u32>>(sum.merge).expect("sum output"),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        *report
            .get::<Vec<u32>>(doubled.merge)
            .expect("doubled output"),
        vec![2, 4, 6, 8]
    );
}

#[test]
fn sharded_task_skips_empty_data_slices() {
    let mut registry = DagRegistry::new("");
    let data = registry
        .register_data_with_key(
            "sparse.columns",
            [1u32, 4],
            |value| {
                if *value == 1 { 0 } else { 3 }
            },
        )
        .expect("register data");
    let stage = registry
        .register_task("sparse.sum", data, |_ctx, view| {
            Ok(vec![view.values().iter().sum::<u32>()])
        })
        .expect("register sharded task");

    let compiled = registry.compile().expect("sparse graph compiles");
    let report = DagRunner::new(4)
        .expect("runner")
        .run_compiled(&compiled)
        .expect("sparse graph runs");

    assert_eq!(
        *report.get::<Vec<u32>>(stage.merge).expect("sparse output"),
        vec![1, 4]
    );
}

#[test]
fn ordered_group_reads_one_soa_column_slice_per_task() {
    let layout = ShardLayout::new(10, 3);
    let columns = Arc::new(
        ShardColumns::partition(layout, [(0, 0, 1u32), (3, 1, 2), (6, 2, 3), (9, 3, 4)])
            .expect("columns partition"),
    );
    let body_columns = Arc::clone(&columns);
    let skip_columns = Arc::clone(&columns);
    let mut registry = DagRegistry::new("");
    let group = registry
        .register_ordered_group(
            "columns_stage",
            &[],
            4,
            move |_ctx, range| {
                let view = body_columns
                    .view(range.index)
                    .ok_or_else(|| TaskError::new("missing shard"))?;
                Ok(vec![view.values().iter().sum::<u32>()])
            },
            move |_ctx, shard| {
                skip_columns
                    .view(shard as u32)
                    .is_none_or(|view| view.is_empty())
            },
            Vec::new,
            |_ctx| false,
            Vec::new,
        )
        .expect("register columns group");

    let compiled = registry.compile().expect("columns graph compiles");
    let report = DagRunner::new(4)
        .expect("runner")
        .run_compiled(&compiled)
        .expect("columns graph runs");
    assert_eq!(
        *report
            .get::<Vec<u32>>(group.merge)
            .expect("merged column sums"),
        vec![1, 2, 3, 4]
    );
}

#[test]
fn dynamic_input_is_read_on_every_run() -> Result<(), RegistryError> {
    let mut registry = DagRegistry::new("test");
    let data = registry.register_input::<u32>("inputs")?;
    let sum = registry.register_task_slice("sum", data, |values: &[u32]| {
        Ok(vec![values.iter().sum::<u32>()])
    })?;

    let compiled = CompiledGraph::<Vec<u32>>::with_workers(registry.compile()?, 2).unwrap();

    let first = compiled.run(vec![1, 2, 3, 4]).expect("first run");
    let second = compiled.run(vec![10, 21]).expect("second run");

    assert_eq!(
        *first.get::<Vec<u32>>(sum.merge).expect("first sum"),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        *second.get::<Vec<u32>>(sum.merge).expect("second sum"),
        vec![10, 21]
    );
    Ok(())
}

#[test]
fn upper_layer_slice_task_hides_shard_types() -> Result<(), RegistryError> {
    let mut registry = DagRegistry::new("");
    registry.register_data("numbers", [1u32, 2, 3, 4])?;

    let sum = registry.register_task_slice("sum", "numbers", |values: &[u32]| {
        Ok(vec![values.iter().sum::<u32>()])
    })?;

    let compiled = registry.compile()?;
    let report = DagRunner::new(4)
        .expect("runner")
        .run_compiled(&compiled)
        .expect("slice graph runs");
    assert_eq!(
        *report.get::<Vec<u32>>(sum.merge).expect("merged sum"),
        vec![1, 2, 3, 4]
    );
    Ok(())
}

#[test]
fn typed_data_keys_resolve_from_names_and_check_type() {
    const NUMBERS: DataKey<ShardColumns<u32>> = DataKey::new("numbers");

    let mut registry = DagRegistry::new("");
    let original = registry
        .register_data("numbers", [1u32, 2, 3, 4])
        .expect("register numbers");

    let by_key = registry.data_key(NUMBERS).expect("resolve typed key");
    let by_string = registry
        .data_handle::<ShardColumns<u32>>("numbers")
        .expect("resolve dynamic string");
    assert_eq!(by_key, original);
    assert_eq!(by_string, original);

    assert!(matches!(
        registry.data_handle::<ShardColumns<u64>>("numbers"),
        Err(RegistryError::DataTypeMismatch { .. })
    ));
    assert!(matches!(
        registry.data_handle::<ShardColumns<u32>>("missing"),
        Err(RegistryError::UnknownData { .. })
    ));

    let bundle = registry
        .data_bundle_by_names::<ShardColumns<u32>>(["numbers"])
        .expect("bundle by names");
    assert_eq!(bundle.len(), 1);
}

#[test]
fn data_bundle_supports_arbitrary_number_of_typed_inputs() -> Result<(), RegistryError> {
    let mut registry = DagRegistry::new("");
    for index in 0..1000 {
        let name = format!("d{index}");
        registry
            .register_data(&name, [index as u32 + 1])
            .expect("bundle input data");
    }

    let handles = (0..1000)
        .map(|index| {
            registry
                .data_handle::<ShardColumns<u32>>(format!("d{index}"))
                .expect("resolve input by name")
        })
        .collect::<Vec<_>>();

    let data = registry.data_bundle(handles.clone());
    let total = registry.register_task_bundle("total", data, move |_ctx, bundle| {
        let mut total = 0u32;
        for handle in &handles {
            let shard = bundle.get(*handle)?;
            let view = shard
                .view()
                .ok_or_else(|| TaskError::new("missing bundle shard"))?;
            total += view.values().iter().sum::<u32>();
        }
        Ok(vec![total])
    })?;

    let compiled = registry.compile()?;
    let report = DagRunner::new(4)
        .expect("runner")
        .run_compiled(&compiled)
        .expect("bundle graph runs");
    assert_eq!(
        *report.get::<Vec<u32>>(total.merge).expect("merged total"),
        vec![500_500]
    );
    Ok(())
}

#[test]
fn claim_group_merges_every_range_once_in_shard_order() {
    let mut registry = DagRegistry::new("");
    let group = registry
        .register_claim_group(
            "claim_stage",
            &[],
            4,
            |_ctx, claimer: &ShardClaimer| {
                let mut parts: Vec<ShardPart<u32>> = Vec::new();
                while let Some(range) = claimer.claim() {
                    parts.push((range, range.index));
                }
                Ok(parts)
            },
            |_ctx, _shard| false,
            Vec::new,
            |_ctx| false,
            Vec::new,
        )
        .expect("claim group registration");

    let compiled = registry.compile().expect("claim graph compiles");
    group.claimer.reset(ShardLayout::new(10, 3));
    let report = DagRunner::new(4)
        .expect("runner")
        .run_compiled(&compiled)
        .expect("claim graph runs");
    assert_eq!(
        *report.get::<Vec<u32>>(group.merge).expect("merged output"),
        vec![0, 1, 2, 3]
    );
}

#[test]
fn claim_group_rejects_incomplete_merge() {
    let mut registry = DagRegistry::new("");
    let group = registry
        .register_claim_group(
            "incomplete_stage",
            &[],
            2,
            |_ctx, claimer: &ShardClaimer| {
                Ok(claimer
                    .claim()
                    .into_iter()
                    .map(|range| (range, 1u32))
                    .collect())
            },
            |_ctx, _shard| false,
            Vec::new,
            |_ctx| false,
            Vec::new,
        )
        .expect("claim group registration");

    let compiled = registry.compile().expect("claim graph compiles");
    group.claimer.reset(ShardLayout::new(10, 3));
    let error = DagRunner::new(2)
        .expect("runner")
        .run_compiled(&compiled)
        .expect_err("incomplete shard set must fail");
    assert!(
        error.to_string().contains("shard") || error.to_string().contains("missing"),
        "unexpected error: {error}"
    );
}

#[test]
fn typed_output_runs_without_report_or_runner() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = DagRegistry::new("test");
    let data = registry.register_input::<u32>("inputs")?;
    let sum = registry.register_task_slice("sum", data, |values: &[u32]| {
        Ok(vec![values.iter().sum::<u32>()])
    })?;

    let graph = CompiledGraph::<Vec<u32>>::with_workers(registry.compile()?, 2)?;
    let output = sum.output::<Vec<u32>>();
    assert_eq!(graph.run_output(vec![6], output)?, vec![6]);
    Ok(())
}
