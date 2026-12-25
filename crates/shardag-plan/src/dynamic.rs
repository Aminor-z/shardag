//! Lifecycle management for dynamically registered compiled sub-DAGs.
//!
//! Determinism invariants:
//! - Mutation (register / activate / release) is only permitted at step boundaries.
//! - Compiled graphs are cached by [`GraphKey`]; conflicting templates fail loudly.
//! - Handles carry `GraphId + generation`; released handles return
//!   [`DynamicError::GraphClosed`].
//! - Activation is governed by logical `activation_step` and bounded by
//!   `max_registrations_per_step`, deferring excess entries in `(activation_step, key)` order.

use std::collections::{BTreeMap, HashMap, HashSet};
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
    InvalidMaxGraphs { value: usize },
    /// `max_registrations_per_step` was outside `1..=u32::MAX`.
    InvalidMaxRegistrationsPerStep { value: usize },
    /// All `u32::MAX + 1` dynamic graph slots have been allocated and retired.
    SlotSpaceExhausted,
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
                write!(
                    f,
                    "dynamic graph key {key:?} conflicts with cached template"
                )
            }
            DynamicError::NotAtStepBoundary => {
                write!(f, "dynamic graphs may only be mutated at a step boundary")
            }
            DynamicError::InvalidMaxGraphs { value } => {
                write!(
                    f,
                    "dynamic graph max_graphs {value} must be within 1..=u32::MAX"
                )
            }
            DynamicError::InvalidMaxRegistrationsPerStep { value } => {
                write!(
                    f,
                    "dynamic graph max_registrations_per_step {value} must be within 1..=u32::MAX"
                )
            }
            DynamicError::SlotSpaceExhausted => {
                write!(
                    f,
                    "dynamic graph GraphId space exhausted (u32::MAX + 1 slots)"
                )
            }
        }
    }
}

impl std::error::Error for DynamicError {}

struct Slot {
    key: Option<GraphKey>,
    generation: u32,
    live: bool,
    compiled: Option<Arc<CompiledDag>>,
}

/// Deterministic dynamic graph registry advanced via [`Self::begin_step`].
pub struct DynamicGraphs {
    max_graphs: usize,
    max_registrations_per_step: usize,
    slots: Vec<Slot>,
    free: Vec<u32>,
    live: HashMap<GraphKey, GraphHandle>,
    pending: BTreeMap<(u64, GraphKey), Arc<CompiledDag>>,
    pending_keys: HashSet<GraphKey>,
    step: u64,
    at_boundary: bool,
    deferred: usize,
    budget_step: Option<u64>,
    step_budget_remaining: usize,
    /// Pending entries with `activation_step <= self.step` already counted as
    /// deferred during `activate_due` for the current step.
    deferred_counted_keys: HashSet<GraphKey>,
}

impl DynamicGraphs {
    /// Construct a new registry.
    ///
    /// # Errors
    /// Returns [`DynamicError::InvalidMaxGraphs`] when `max_graphs` is outside
    /// `1..=u32::MAX`, or [`DynamicError::InvalidMaxRegistrationsPerStep`] when
    /// `max_registrations_per_step` is outside `1..=u32::MAX`.
    pub fn new(max_graphs: usize, max_registrations_per_step: usize) -> Result<Self, DynamicError> {
        if max_graphs == 0 || max_graphs > u32::MAX as usize {
            return Err(DynamicError::InvalidMaxGraphs { value: max_graphs });
        }
        if max_registrations_per_step == 0 || max_registrations_per_step > u32::MAX as usize {
            return Err(DynamicError::InvalidMaxRegistrationsPerStep {
                value: max_registrations_per_step,
            });
        }
        Ok(DynamicGraphs {
            max_graphs,
            max_registrations_per_step,
            slots: Vec::new(),
            free: Vec::new(),
            live: HashMap::new(),
            pending: BTreeMap::new(),
            pending_keys: HashSet::new(),
            step: 0,
            at_boundary: true,
            deferred: 0,
            budget_step: None,
            step_budget_remaining: max_registrations_per_step,
            deferred_counted_keys: HashSet::new(),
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
    ///
    /// # Panics
    /// Panics if `step < self.step()`.
    pub fn begin_step(&mut self, step: u64) {
        assert!(step >= self.step, "step must be monotonic");
        if step > self.step {
            self.deferred_counted_keys.clear();
        }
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
        if let Some(handle) = self.live.get(&key).copied() {
            let slot_opt = self.slots.get(handle.id.0 as usize);
            match slot_opt {
                Some(slot) if slot.generation == handle.generation && slot.live => {
                    if slot
                        .compiled
                        .as_ref()
                        .is_none_or(|existing| !Arc::ptr_eq(existing, &compiled))
                    {
                        return Err(DynamicError::KeyConflict { key });
                    }
                    return Ok(Some(handle));
                }
                _ => {
                    self.live.remove(&key);
                }
            }
        }
        if self.pending_keys.contains(&key) {
            return Err(DynamicError::KeyConflict { key });
        }
        if self.live.len() + self.pending.len() >= self.max_graphs {
            return Err(DynamicError::GraphLimitReached {
                limit: self.max_graphs,
            });
        }
        self.pending_keys.insert(key.clone());
        self.pending.insert((activation_step, key), compiled);
        Ok(None)
    }

    /// Fallible variant of [`Self::activate_due`] returning
    /// [`DynamicError::NotAtStepBoundary`] or [`DynamicError::SlotSpaceExhausted`]
    /// instead of panicking.
    pub fn try_activate_due(&mut self) -> Result<Vec<(GraphKey, GraphHandle)>, DynamicError> {
        if !self.at_boundary {
            return Err(DynamicError::NotAtStepBoundary);
        }
        self.activate_due_inner()
    }

    /// Activate pending graphs whose `activation_step <= self.step()`, ordered
    /// by `(activation_step, key)`. Entries exceeding
    /// `max_registrations_per_step` are deferred and counted in [`Self::deferred`].
    ///
    /// # Panics
    /// Panics if called outside a step boundary (`!self.at_boundary()`) or if
    /// slot space is exhausted ([`DynamicError::SlotSpaceExhausted`]); prefer
    /// [`Self::try_activate_due`] to handle slot exhaustion fallibly.
    pub fn activate_due(&mut self) -> Vec<(GraphKey, GraphHandle)> {
        assert!(
            self.at_boundary,
            "dynamic graph activation must happen at a step boundary"
        );
        self.activate_due_inner()
            .unwrap_or_else(|err| panic!("{err}"))
    }

    fn activate_due_inner(&mut self) -> Result<Vec<(GraphKey, GraphHandle)>, DynamicError> {
        if self.budget_step != Some(self.step) {
            self.budget_step = Some(self.step);
            self.step_budget_remaining = self.max_registrations_per_step;
        }
        // Pre-check slot headroom so `SlotSpaceExhausted` fails atomically
        // without partially activating earlier due entries. Only scan pending
        // entries when `step_budget_remaining` could actually exceed remaining space.
        let max_new_slots = self.step_budget_remaining.saturating_sub(self.free.len());
        let max_slots = (u32::MAX as usize).saturating_add(1);
        let available_new_slots = max_slots.saturating_sub(self.slots.len());
        if max_new_slots > available_new_slots {
            let to_activate = self
                .pending
                .keys()
                .take_while(|(step, _)| *step <= self.step)
                .take(self.step_budget_remaining)
                .count();
            let new_slots_needed = to_activate.saturating_sub(self.free.len());
            if new_slots_needed > available_new_slots {
                return Err(DynamicError::SlotSpaceExhausted);
            }
        }
        let mut activated = Vec::new();
        while let Some(first_entry) = self.pending.first_entry() {
            if first_entry.key().0 > self.step {
                break;
            }
            if self.step_budget_remaining == 0 {
                for (_, key) in self
                    .pending
                    .keys()
                    .take_while(|(step, _)| *step <= self.step)
                {
                    if !self.deferred_counted_keys.contains(key) {
                        self.deferred_counted_keys.insert(key.clone());
                        self.deferred = self.deferred.saturating_add(1);
                    }
                }
                break;
            }
            let ((_, key), compiled) = first_entry.remove_entry();
            self.pending_keys.remove(&key);
            let (slot_id, generation) = if let Some(id) = self.free.pop() {
                let slot = &mut self.slots[id as usize];
                let generation = slot.generation.max(1);
                slot.key = Some(key.clone());
                slot.generation = generation;
                slot.live = true;
                slot.compiled = Some(compiled);
                (id, generation)
            } else {
                let id = self.slots.len() as u32;
                self.slots.push(Slot {
                    key: Some(key.clone()),
                    generation: 1,
                    live: true,
                    compiled: Some(compiled),
                });
                (id, 1)
            };
            let handle = GraphHandle {
                id: GraphId(slot_id),
                generation,
            };
            self.live.insert(key.clone(), handle);
            activated.push((key, handle));
            self.step_budget_remaining -= 1;
        }
        Ok(activated)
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
        slot.compiled = None;
        let key = slot.key.take();
        if slot.generation != u32::MAX {
            slot.generation += 1;
            self.free.push(handle.id.0);
        }
        if let Some(key) = key {
            self.live.remove(&key);
        }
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
        slot.compiled.as_ref().ok_or(DynamicError::GraphClosed {
            id: handle.id,
            generation: handle.generation,
        })
    }

    /// Look up the live handle registered under `key`.
    pub fn handle_for(&self, key: &GraphKey) -> Option<GraphHandle> {
        let handle = self.live.get(key).copied()?;
        let slot = self.slots.get(handle.id.0 as usize)?;
        (slot.live && slot.generation == handle.generation).then_some(handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_graph_limits_are_returned_not_panicked() {
        assert!(matches!(
            DynamicGraphs::new(0, 1),
            Err(DynamicError::InvalidMaxGraphs { value: 0 })
        ));
        assert!(matches!(
            DynamicGraphs::new(1, 0),
            Err(DynamicError::InvalidMaxRegistrationsPerStep { value: 0 })
        ));
        if let Some(over) = (u32::MAX as usize).checked_add(1) {
            assert!(matches!(
                DynamicGraphs::new(over, 1),
                Err(DynamicError::InvalidMaxGraphs { value }) if value == over
            ));
            assert!(matches!(
                DynamicGraphs::new(1, over),
                Err(DynamicError::InvalidMaxRegistrationsPerStep { value }) if value == over
            ));
        }
    }
}
