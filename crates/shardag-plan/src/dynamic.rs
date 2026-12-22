//! Lifecycle management for dynamically registered compiled sub-DAGs.
//!
//! Determinism invariants:
//! - Mutation (register / activate / release) is only permitted at step boundaries.
//! - Compiled graphs are cached by [`GraphKey`]; conflicting templates fail loudly.
//! - Handles carry `GraphId + generation`; released handles return
//!   [`DynamicError::GraphClosed`].
//! - Activation is governed by logical `activation_step` and bounded by
//!   `max_registrations_per_step`, deferring excess entries in sorted key order.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::compile::CompiledDag;

/// Stable template key (`namespace/template_name`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphKey(pub String);

impl GraphKey {
    pub fn new(key: impl Into<String>) -> Self {
        GraphKey(key.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphId(u32);

impl GraphId {
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Generation-checked handle to a registered dynamic graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphHandle {
    id: GraphId,
    generation: u32,
}

impl GraphHandle {
    pub const fn id(self) -> GraphId {
        self.id
    }

    pub const fn generation(self) -> u32 {
        self.generation
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DynamicError {
    /// Handle refers to a closed or recycled graph slot.
    GraphClosed { id: GraphId, generation: u32 },
    /// Live + pending graphs reached `max_graphs`.
    GraphLimitReached { limit: usize },
    /// Registration conflicts with an existing live or pending graph under the same key.
    KeyConflict { key: GraphKey },
    /// Attempted to mutate dynamic graphs outside a step boundary.
    NotAtStepBoundary,
    /// `max_graphs` was outside `1..=u32::MAX`.
    InvalidLimit { max_graphs: usize },
}

impl std::fmt::Display for DynamicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DynamicError::GraphClosed { id, generation } => {
                write!(f, "graph {id:?} generation {generation} is closed")
            }
            DynamicError::GraphLimitReached { limit } => {
                write!(f, "dynamic graph limit {limit} reached")
            }
            DynamicError::KeyConflict { key } => {
                write!(f, "dynamic graph key {key:?} conflicts with cached template")
            }
            DynamicError::NotAtStepBoundary => {
                write!(
                    f,
                    "dynamic graphs may only be mutated at a step boundary"
                )
            }
            DynamicError::InvalidLimit { max_graphs } => {
                write!(
                    f,
                    "dynamic graph limit {max_graphs} must be within 1..=u32::MAX"
                )
            }
        }
    }
}

impl std::error::Error for DynamicError {}

struct Slot {
    key: GraphKey,
    generation: u32,
    live: bool,
    compiled: Arc<CompiledDag>,
}

struct Pending {
    key: GraphKey,
    compiled: Arc<CompiledDag>,
    activation_step: u64,
}

/// Deterministic dynamic graph registry advanced via [`Self::begin_step`].
pub struct DynamicGraphs {
    max_graphs: usize,
    max_registrations_per_step: usize,
    slots: Vec<Slot>,
    free: Vec<u32>,
    cache: BTreeMap<GraphKey, GraphHandle>,
    live: BTreeMap<GraphKey, GraphHandle>,
    pending: Vec<Pending>,
    step: u64,
    at_boundary: bool,
    deferred: usize,
}

impl DynamicGraphs {
    /// Construct a new registry.
    ///
    /// # Errors
    /// Returns [`DynamicError::InvalidLimit`] when `max_graphs == 0` or exceeds `u32::MAX`.
    pub fn new(max_graphs: usize, max_registrations_per_step: usize) -> Result<Self, DynamicError> {
        if max_graphs == 0 || max_graphs > u32::MAX as usize {
            return Err(DynamicError::InvalidLimit { max_graphs });
        }
        Ok(DynamicGraphs {
            max_graphs,
            max_registrations_per_step,
            slots: Vec::new(),
            free: Vec::new(),
            cache: BTreeMap::new(),
            live: BTreeMap::new(),
            pending: Vec::new(),
            step: 0,
            at_boundary: true,
            deferred: 0,
        })
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    pub fn max_graphs(&self) -> usize {
        self.max_graphs
    }

    pub fn max_registrations_per_step(&self) -> usize {
        self.max_registrations_per_step
    }

    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn deferred(&self) -> usize {
        self.deferred
    }

    pub fn at_boundary(&self) -> bool {
        self.at_boundary
    }

    /// Enter the step boundary for logical `step`.
    pub fn begin_step(&mut self, step: u64) {
        assert!(step >= self.step, "step must be monotonic");
        self.step = step;
        self.at_boundary = true;
    }

    /// Leave the step boundary before executing DAG tasks.
    pub fn end_boundary(&mut self) {
        self.at_boundary = false;
    }

    /// Register a compiled graph for activation at `activation_step`.
    /// Returns `Ok(Some(handle))` on cache hit or `Ok(None)` when queued.
    pub fn register(
        &mut self,
        key: GraphKey,
        compiled: Arc<CompiledDag>,
        activation_step: u64,
    ) -> Result<Option<GraphHandle>, DynamicError> {
        if !self.at_boundary {
            return Err(DynamicError::NotAtStepBoundary);
        }
        if let Some(handle) = self.cache.get(&key).copied() {
            let slot = &self.slots[handle.id.0 as usize];
            if slot.generation != handle.generation || !slot.live {
                self.cache.remove(&key);
            } else if !Arc::ptr_eq(&slot.compiled, &compiled) {
                return Err(DynamicError::KeyConflict { key });
            } else {
                self.live.insert(key, handle);
                return Ok(Some(handle));
            }
        }
        if self.pending.iter().any(|entry| entry.key == key) {
            return Err(DynamicError::KeyConflict { key });
        }
        if self.slots.iter().filter(|slot| slot.live).count() + self.pending.len()
            >= self.max_graphs
        {
            return Err(DynamicError::GraphLimitReached {
                limit: self.max_graphs,
            });
        }
        self.pending.push(Pending {
            key,
            compiled,
            activation_step,
        });
        self.pending.sort_by(|a, b| {
            a.activation_step
                .cmp(&b.activation_step)
                .then(a.key.cmp(&b.key))
        });
        Ok(None)
    }

    /// Activate pending graphs whose `activation_step <= self.step()`, ordered
    /// by `(activation_step, key)`. Entries exceeding
    /// `max_registrations_per_step` are deferred and counted in [`Self::deferred`].
    pub fn activate_due(&mut self) -> Vec<(GraphKey, GraphHandle)> {
        assert!(
            self.at_boundary,
            "dynamic graph activation must happen at a step boundary"
        );
        let mut activated = Vec::new();
        let mut budget = self.max_registrations_per_step;
        let mut remaining = Vec::new();
        let mut pending = std::mem::take(&mut self.pending);
        pending.sort_by(|a, b| {
            a.activation_step
                .cmp(&b.activation_step)
                .then(a.key.cmp(&b.key))
        });
        for entry in pending {
            if entry.activation_step > self.step {
                remaining.push(entry);
                continue;
            }
            if budget == 0 {
                self.deferred += 1;
                remaining.push(entry);
                continue;
            }
            let slot_id = if let Some(id) = self.free.pop() {
                id
            } else {
                let index = u32::try_from(self.slots.len())
                    .expect("dynamic graph GraphId space exhausted (u32::MAX slots)");
                self.slots.push(Slot {
                    key: entry.key.clone(),
                    generation: 0,
                    live: false,
                    compiled: Arc::clone(&entry.compiled),
                });
                index
            };
            let generation = self.slots[slot_id as usize]
                .generation
                .saturating_add(1)
                .max(1);
            self.slots[slot_id as usize] = Slot {
                key: entry.key.clone(),
                generation,
                live: true,
                compiled: entry.compiled,
            };
            let handle = GraphHandle {
                id: GraphId(slot_id),
                generation,
            };
            self.cache.insert(entry.key.clone(), handle);
            self.live.insert(entry.key.clone(), handle);
            activated.push((entry.key, handle));
            budget -= 1;
        }
        self.pending = remaining;
        activated
    }

    /// Close a dynamic graph and bump its slot generation so stale handles fail.
    pub fn release(&mut self, handle: GraphHandle) -> Result<(), DynamicError> {
        if !self.at_boundary {
            return Err(DynamicError::NotAtStepBoundary);
        }
        let slot = self
            .slots
            .get_mut(handle.id.0 as usize)
            .ok_or(DynamicError::GraphClosed {
                id: handle.id,
                generation: handle.generation,
            })?;
        if !slot.live || slot.generation != handle.generation {
            return Err(DynamicError::GraphClosed {
                id: handle.id,
                generation: handle.generation,
            });
        }
        slot.live = false;
        if slot.generation != u32::MAX {
            slot.generation += 1;
            self.free.push(handle.id.0);
        }
        let key = slot.key.clone();
        self.live.remove(&key);
        self.cache.remove(&key);
        Ok(())
    }

    /// Look up a live compiled graph by handle.
    pub fn get(&self, handle: GraphHandle) -> Result<&Arc<CompiledDag>, DynamicError> {
        let slot = self
            .slots
            .get(handle.id.0 as usize)
            .ok_or(DynamicError::GraphClosed {
                id: handle.id,
                generation: handle.generation,
            })?;
        if !slot.live || slot.generation != handle.generation {
            return Err(DynamicError::GraphClosed {
                id: handle.id,
                generation: handle.generation,
            });
        }
        Ok(&slot.compiled)
    }

    /// Look up the live handle registered under `key`.
    pub fn handle_for(&self, key: &GraphKey) -> Option<GraphHandle> {
        self.live.get(key).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_graph_limits_are_returned_not_panicked() {
        assert!(matches!(
            DynamicGraphs::new(0, 1),
            Err(DynamicError::InvalidLimit { max_graphs: 0 })
        ));
        assert!(matches!(
            DynamicGraphs::new(u32::MAX as usize + 1, 1),
            Err(DynamicError::InvalidLimit { .. })
        ));
    }
}
