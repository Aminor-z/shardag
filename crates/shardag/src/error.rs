//! Unified error for the typed graph API.
//!
//! Lower-level crates keep their focused [`RegistryError`] / [`RunError`] types;
//! callers of [`crate::DagGraph`] / [`crate::GraphRun`] only need [`DagError`].

use shardag_exec::{DagRunnerError, RunError};
use shardag_graph::RegistryError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DagError {
    Registry(RegistryError),
    Runner(DagRunnerError),
    Run(RunError),
}

impl DagError {
    #[cold]
    pub fn registry(error: RegistryError) -> Self {
        Self::Registry(error)
    }

    #[cold]
    pub fn runner(error: DagRunnerError) -> Self {
        Self::Runner(error)
    }

    #[cold]
    pub fn run(error: RunError) -> Self {
        Self::Run(error)
    }
}

impl From<RegistryError> for DagError {
    #[cold]
    fn from(value: RegistryError) -> Self {
        Self::Registry(value)
    }
}

impl From<DagRunnerError> for DagError {
    #[cold]
    fn from(value: DagRunnerError) -> Self {
        Self::Runner(value)
    }
}

impl From<RunError> for DagError {
    #[cold]
    fn from(value: RunError) -> Self {
        Self::Run(value)
    }
}

impl std::fmt::Display for DagError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Registry(error) => std::fmt::Display::fmt(error, f),
            Self::Runner(error) => std::fmt::Display::fmt(error, f),
            Self::Run(error) => std::fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for DagError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Registry(error) => Some(error),
            Self::Runner(error) => Some(error),
            Self::Run(error) => Some(error),
        }
    }
}
