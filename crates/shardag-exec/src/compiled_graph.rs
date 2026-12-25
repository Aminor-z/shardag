//! Compiled static graph wrapper combining a [`CompiledDag`] with a [`DagRunner`].

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;

use shardag_graph::Output;
use shardag_plan::CompiledDag;

use crate::report::{RunError, RunReport};
use crate::runner::{DagRunner, DagRunnerError};

/// Combined per-run input and shared environment injected by
/// [`CompiledGraph::run_with_env`], preventing type collisions inside `RunOptions::env`.
pub struct GraphEnv<I, E> {
    pub input: Arc<I>,
    pub env: Arc<E>,
}

/// A compiled static graph with a fixed input type (and optional shared
/// environment type `E`) and its own worker pool.
///
/// The topology and runner are created once; each [`Self::run`] call supplies
/// the same typed input. [`Self::run_with`] remains available for callers that
/// intentionally share one runner across several graphs.
pub struct CompiledGraph<I, E = ()> {
    dag: CompiledDag,
    runner: DagRunner,
    _marker: PhantomData<fn() -> (I, E)>,
}

impl<I, E> CompiledGraph<I, E>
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

    /// Alias for [`Self::new`] when pairing a DAG with a runner for a typed environment `E`.
    pub fn with_env_runner(dag: CompiledDag, runner: DagRunner) -> Self {
        Self::new(dag, runner)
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

    /// Execute one run and return the full [`RunReport`], injecting `input` into
    /// the single-consumer owned input slot (`TaskContext::take_owned_input`) for
    /// zero-clone partitioning in `DagGraph<Vec<T>, E>::input`.
    #[inline]
    pub fn run_with_owned_input(&self, input: I) -> Result<RunReport, RunError> {
        let options = crate::runner::RunOptions {
            collect_timings: true,
            ..crate::runner::RunOptions::default()
        };
        self.runner
            .run_compiled_with_owned_input(&self.dag, options, Box::new(input))
    }

    /// Execute one run using the graph-owned worker pool (enables `collect_timings`
    /// on `Profiled` runners via [`crate::runner::RunOptions::with_env`]).
    #[inline]
    pub fn run(&self, input: I) -> Result<RunReport, RunError> {
        self.runner
            .run_compiled_with_env(&self.dag, Arc::new(input))
    }

    /// Execute one run with explicit [`crate::runner::RunOptions`] and `input`.
    ///
    /// Note: `options.env` is replaced with `Some(Arc::new(input))`, and unlike
    /// [`Self::run`] (which enables `collect_timings`), `options.collect_timings`
    /// is respected as passed.
    #[inline]
    pub fn run_with_options(
        &self,
        input: I,
        mut options: crate::runner::RunOptions,
    ) -> Result<RunReport, RunError> {
        options.env = Some(Arc::new(input));
        self.runner.run_compiled_with(&self.dag, options)
    }

    /// Execute one run with a bounded `wait_timeout`.
    #[inline]
    pub fn run_with_timeout(
        &self,
        input: I,
        timeout: std::time::Duration,
    ) -> Result<RunReport, RunError> {
        self.runner.run_compiled_with_timeout(
            &self.dag,
            crate::runner::RunOptions::with_env(Arc::new(input)),
            timeout,
        )
    }

    /// Execute one run on an externally owned runner (advanced use).
    #[inline]
    pub fn run_with(&self, runner: &DagRunner, input: I) -> Result<RunReport, RunError> {
        runner.run_compiled_with_env(&self.dag, Arc::new(input))
    }

    /// Execute one run and return a typed output directly (zero-copy when uniquely owned).
    #[inline]
    pub fn run_output<T>(&self, input: I, output: Output<T>) -> Result<T, RunError>
    where
        T: Any + Clone + Send + Sync + 'static,
    {
        let mut report = self.run(input)?;
        report.take_output(output).ok_or(RunError::MissingOutput {
            task: output.task(),
        })
    }

    /// Execute one run and extract a `!Clone` typed output by value.
    #[inline]
    pub fn run_output_owned<T>(
        &self,
        input: I,
        output: Output<T>,
    ) -> Result<Result<T, shardag_graph::TaskError>, RunError>
    where
        T: Any + Send + Sync + 'static,
    {
        let mut report = self.run(input)?;
        Ok(report.take_output_owned(output))
    }
}

impl<I, E> CompiledGraph<I, E>
where
    I: Any + Send + Sync + 'static,
    E: Any + Send + Sync + 'static,
{
    /// Execute one run injecting [`GraphEnv`] (both `input` and `env`) into `RunOptions::env`.
    #[inline]
    pub fn run_with_env(&self, input: I, env: Arc<E>) -> Result<RunReport, RunError> {
        self.run_with_env_on(&self.runner, input, env)
    }

    /// Execute one run with [`GraphEnv`] on an externally owned runner.
    #[inline]
    pub fn run_with_env_on(
        &self,
        runner: &DagRunner,
        input: I,
        env: Arc<E>,
    ) -> Result<RunReport, RunError> {
        let combined = Arc::new(GraphEnv {
            input: Arc::new(input),
            env,
        });
        runner.run_compiled_with_env(&self.dag, combined)
    }

    /// Execute one run with [`GraphEnv`] and explicit [`crate::runner::RunOptions`].
    ///
    /// Note: `options.env` is replaced with `Arc::new(GraphEnv { input, env })`;
    /// `options.collect_timings` is respected as passed.
    #[inline]
    pub fn run_with_env_options(
        &self,
        input: I,
        env: Arc<E>,
        mut options: crate::runner::RunOptions,
    ) -> Result<RunReport, RunError> {
        options.env = Some(Arc::new(GraphEnv {
            input: Arc::new(input),
            env,
        }));
        self.runner.run_compiled_with(&self.dag, options)
    }

    /// Execute one run with [`GraphEnv`] and a bounded `wait_timeout`.
    #[inline]
    pub fn run_with_env_timeout(
        &self,
        input: I,
        env: Arc<E>,
        timeout: std::time::Duration,
    ) -> Result<RunReport, RunError> {
        let combined = Arc::new(GraphEnv {
            input: Arc::new(input),
            env,
        });
        self.runner.run_compiled_with_timeout(
            &self.dag,
            crate::runner::RunOptions::with_env(combined),
            timeout,
        )
    }

    /// Execute one run with [`GraphEnv`] and extract a `!Clone` typed output by value.
    #[inline]
    pub fn run_output_owned_with_env<T>(
        &self,
        input: I,
        env: Arc<E>,
        output: Output<T>,
    ) -> Result<Result<T, shardag_graph::TaskError>, RunError>
    where
        T: Any + Send + Sync + 'static,
    {
        let mut report = self.run_with_env(input, env)?;
        Ok(report.take_output_owned(output))
    }

    /// Execute one run with [`GraphEnv`] and return a typed output directly
    /// (zero-copy when uniquely owned).
    #[inline]
    pub fn run_output_with_env<T>(
        &self,
        input: I,
        env: Arc<E>,
        output: Output<T>,
    ) -> Result<T, RunError>
    where
        T: Any + Clone + Send + Sync + 'static,
    {
        let mut report = self.run_with_env(input, env)?;
        report.take_output(output).ok_or(RunError::MissingOutput {
            task: output.task(),
        })
    }
}
