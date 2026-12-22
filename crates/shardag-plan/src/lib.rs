//! Layer 2 (`shardag-plan`): static DAG compilation, diagnostics, and
//! deterministic dynamic graph lifecycle management.

pub mod compile;
pub mod dynamic;

pub use compile::{
    CompileRegistryExt, CompiledDag, CompiledPlan, PlanDiagnostics, compile_registry,
};
pub use dynamic::{DynamicError, DynamicGraphs, GraphHandle, GraphId, GraphKey};
