//! Compiled static graph wrapper combining a [`CompiledDag`] with a [`DagRunner`].

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;

use shardag_graph::Output;
use shardag_plan::CompiledDag;

use crate::report::{RunError, RunReport};
use crate::runner::{DagRunner, DagRunnerError};

/// A compiled static graph with a fixed input type and its own worker pool.
///
/// The topology and runner are created once; each [`Self::run`] call supplies
/// the same typed input. [`Self::run_with`] remains available for callers that
/// intentionally share one runner across several graphs.
pub struct CompiledGraph<I> {
    dag: CompiledDag,
    runner: DagRunner,
    _marker: PhantomData<fn() -> I>,
}

impl<I> CompiledGraph<I>
where
    I: Any + Send + Sync + 'static,
{
    /// Pair an already-compiled DAG with an existing [`DagRunner`].
    pub fn new(dag: CompiledDag, runner: DagRunner) -> Self {
        Self {
            dag,
            runner,
            _marker: PhantomData,
        }
    }

    /// Compile-time helper that spawns a dedicated [`DagRunner`] with `workers` threads.
    pub fn with_workers(dag: CompiledDag, workers: usize) -> Result<Self, DagRunnerError> {
        Ok(Self::new(dag, DagRunner::new(workers)?))
    }

    pub fn dag(&self) -> &CompiledDag {
        &self.dag
    }

    pub fn runner(&self) -> &DagRunner {
        &self.runner
    }

    /// Execute one run using the graph-owned worker pool.
    pub fn run(&self, input: I) -> Result<RunReport, RunError> {
        self.runner
            .run_compiled_with_env(&self.dag, Arc::new(input))
    }

    /// Execute one run on an externally owned runner (advanced use).
    pub fn run_with(&self, runner: &DagRunner, input: I) -> Result<RunReport, RunError> {
        runner.run_compiled_with_env(&self.dag, Arc::new(input))
    }

    /// Execute one run and return a typed output directly.
    pub fn run_output<T>(&self, input: I, output: Output<T>) -> Result<T, RunError>
    where
        T: Any + Clone + Send + Sync + 'static,
    {
        let report = self.run(input)?;
        report
            .get_output(output)
            .map(|value| value.as_ref().clone())
            .ok_or(RunError::MissingOutput {
                task: output.task(),
            })
    }
}
