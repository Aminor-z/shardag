//! Static step-event storage (`(event, key)`) and bounded dynamic [`EventBus`].
//!
//! Two deliberately distinct semantics:
//! - **Static keys** are declared at registration time and lowered into DAG
//!   dependency edges. Tasks use [`crate::TaskContext::emit`] and
//!   [`crate::TaskContext::events`]; payloads are merged in deterministic
//!   producer `TaskId` order.
//! - **Dynamic keys** never enter the static DAG hot path. They flow through
//!   [`EventBus`], which enforces hard capacity, per-step new-key quotas,
//!   TTL reaping, and generation-checked [`SymbolHandle`]s.

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::task::{TaskId, TaskOutput};

/// Static event storage: `(event, key) -> TaskId -> payload`.
///
/// One instance is created per DAG run and discarded when the step completes.
/// Exposed as `pub` for `shardag-exec` plumbing.
#[derive(Default)]
pub struct EventStore {
    values: BTreeMap<String, BTreeMap<String, BTreeMap<TaskId, TaskOutput>>>,
}

impl EventStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, event: &str, key: &str, producer: TaskId, value: TaskOutput) {
        if let Some(by_key) = self.values.get_mut(event) {
            if let Some(by_producer) = by_key.get_mut(key) {
                by_producer.insert(producer, value);
            } else {
                let mut by_producer = BTreeMap::new();
                by_producer.insert(producer, value);
                by_key.insert(key.to_string(), by_producer);
            }
        } else {
            let mut by_producer = BTreeMap::new();
            by_producer.insert(producer, value);
            let mut by_key = BTreeMap::new();
            by_key.insert(key.to_string(), by_producer);
            self.values.insert(event.to_string(), by_key);
        }
    }

    pub fn get(&self, event: &str, key: &str) -> Option<&BTreeMap<TaskId, TaskOutput>> {
        self.values.get(event)?.get(key)
    }
}

/// Generation-checked handle for a dynamically interned event key.
/// Reaped keys bump their generation so stale handles fail with `StaleSymbol`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymbolHandle {
    id: u32,
    generation: u32,
}

impl SymbolHandle {
    pub const fn id(self) -> u32 {
        self.id
    }

    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Recoverable errors returned by [`EventBus`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EventBusError {
    /// Interner capacity was 0 and cannot register any keys.
    InvalidCapacity,
    /// Interner table reached its configured capacity ceiling.
    CapacityExceeded,
    /// Current step's new-key quota is exhausted; caller should defer deterministically.
    NewKeyQuotaExceeded,
    /// Handle refers to a key that was reaped or recycled.
    StaleSymbol { id: u32, generation: u32 },
    /// Handle id does not exist in the interner table.
    UnknownSymbol { id: u32 },
}

impl std::fmt::Display for EventBusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EventBusError::InvalidCapacity => write!(f, "event bus capacity must be > 0"),
            EventBusError::CapacityExceeded => write!(f, "event bus capacity exceeded"),
            EventBusError::NewKeyQuotaExceeded => {
                write!(f, "event bus new-key quota exceeded for this step")
            }
            EventBusError::StaleSymbol { id, generation } => {
                write!(f, "dynamic key {id} generation {generation} is stale")
            }
            EventBusError::UnknownSymbol { id } => write!(f, "unknown dynamic key id {id}"),
        }
    }
}

impl std::error::Error for EventBusError {}

struct KeyEntry {
    name: Arc<str>,
    generation: u32,
    last_used_step: u64,
    live: bool,
}

/// Bounded dynamic event bus with per-step new-key quotas and TTL reaping.
///
/// Payloads are stored by `(symbol, producer TaskId)` so reads are always
/// returned in deterministic `TaskId` order. Payloads are cleared at step
/// boundaries and never leak across steps.
pub struct EventBus {
    capacity: usize,
    max_new_keys_per_step: usize,
    ttl_steps: u64,
    step: u64,
    symbols: HashMap<Arc<str>, SymbolHandle>,
    keys: Vec<KeyEntry>,
    free: Vec<u32>,
    new_this_step: usize,
    deferred: usize,
    reaped: u64,
    payloads: BTreeMap<(u32, u32), BTreeMap<TaskId, Arc<dyn Any + Send + Sync>>>,
}

impl EventBus {
    /// Create a new bounded event bus.
    ///
    /// # Errors
    /// Returns [`EventBusError::InvalidCapacity`] when `capacity == 0`.
    pub fn new(
        capacity: usize,
        max_new_keys_per_step: usize,
        ttl_steps: u64,
    ) -> Result<Self, EventBusError> {
        if capacity == 0 {
            return Err(EventBusError::InvalidCapacity);
        }
        Ok(EventBus {
            capacity,
            max_new_keys_per_step,
            ttl_steps,
            step: 0,
            symbols: HashMap::new(),
            keys: Vec::new(),
            free: Vec::new(),
            new_this_step: 0,
            deferred: 0,
            reaped: 0,
            payloads: BTreeMap::new(),
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn max_new_keys_per_step(&self) -> usize {
        self.max_new_keys_per_step
    }

    pub fn ttl_steps(&self) -> u64 {
        self.ttl_steps
    }

    /// Number of currently live keys.
    #[inline]
    pub fn live_keys(&self) -> usize {
        self.keys.len() - self.free.len()
    }

    /// Number of keys newly interned during the current step.
    pub fn new_keys_this_step(&self) -> usize {
        self.new_this_step
    }

    /// Number of intern requests rejected due to quota or capacity.
    pub fn deferred(&self) -> usize {
        self.deferred
    }

    /// Total number of keys reaped by TTL expiration.
    pub fn reaped(&self) -> u64 {
        self.reaped
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    /// Advance to `step`, clear previous payloads, and reap expired keys in
    /// deterministic id order.
    pub fn begin_step(&mut self, step: u64) {
        self.step = step;
        self.new_this_step = 0;
        self.payloads.clear();
        let ttl = self.ttl_steps;
        for id in 0..self.keys.len() {
            let entry = &mut self.keys[id];
            if !entry.live {
                continue;
            }
            if step.saturating_sub(entry.last_used_step) > ttl {
                entry.live = false;
                entry.generation = entry.generation.wrapping_add(1).max(1);
                self.symbols.remove(&entry.name);
                self.free.push(id as u32);
                self.reaped += 1;
            }
        }
    }

    /// Intern a dynamic key, enforcing per-step new-key quota and total capacity.
    pub fn intern(&mut self, key: &str) -> Result<SymbolHandle, EventBusError> {
        if let Some(handle) = self.symbols.get(key).copied() {
            self.keys[handle.id as usize].last_used_step = self.step;
            return Ok(handle);
        }
        if self.new_this_step >= self.max_new_keys_per_step {
            self.deferred += 1;
            return Err(EventBusError::NewKeyQuotaExceeded);
        }
        if self.live_keys() >= self.capacity && self.free.is_empty() {
            self.deferred += 1;
            return Err(EventBusError::CapacityExceeded);
        }
        let name: Arc<str> = Arc::from(key);
        let (id, generation) = if let Some(id) = self.free.pop() {
            let entry = &mut self.keys[id as usize];
            let generation = entry.generation.max(1);
            entry.name = Arc::clone(&name);
            entry.generation = generation;
            entry.last_used_step = self.step;
            entry.live = true;
            (id, generation)
        } else {
            let id = self.keys.len() as u32;
            self.keys.push(KeyEntry {
                name: Arc::clone(&name),
                generation: 1,
                last_used_step: self.step,
                live: true,
            });
            (id, 1)
        };
        let handle = SymbolHandle { id, generation };
        self.symbols.insert(name, handle);
        self.new_this_step += 1;
        Ok(handle)
    }

    /// Resolve a live handle back to its string key.
    pub fn name(&self, handle: SymbolHandle) -> Result<&str, EventBusError> {
        self.check(handle)?;
        Ok(&self.keys[handle.id as usize].name)
    }

    fn check(&self, handle: SymbolHandle) -> Result<(), EventBusError> {
        let entry = self
            .keys
            .get(handle.id as usize)
            .ok_or(EventBusError::UnknownSymbol { id: handle.id })?;
        if !entry.live || entry.generation != handle.generation {
            return Err(EventBusError::StaleSymbol {
                id: handle.id,
                generation: handle.generation,
            });
        }
        Ok(())
    }

    /// Publish a payload for `(handle, producer)`. Repeated publishes from the
    /// same producer overwrite the previous value for this step.
    pub fn publish<T: Any + Send + Sync>(
        &mut self,
        handle: SymbolHandle,
        producer: TaskId,
        value: T,
    ) -> Result<(), EventBusError> {
        self.check(handle)?;
        self.keys[handle.id as usize].last_used_step = self.step;
        self.payloads
            .entry((handle.id, handle.generation))
            .or_default()
            .insert(producer, Arc::new(value));
        Ok(())
    }

    /// Read all payloads published for `handle` in deterministic `TaskId` order.
    pub fn read<T: Any + Send + Sync>(
        &self,
        handle: SymbolHandle,
    ) -> Result<Vec<(TaskId, Arc<T>)>, EventBusError> {
        self.check(handle)?;
        let Some(values) = self.payloads.get(&(handle.id, handle.generation)) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(values.len());
        for (producer, value) in values {
            let typed = Arc::clone(value)
                .downcast::<T>()
                .map_err(|_| EventBusError::UnknownSymbol { id: handle.id })?;
            out.push((*producer, typed));
        }
        Ok(out)
    }

    /// Number of distinct symbol keys with payloads published in the current step.
    pub fn published_count(&self) -> usize {
        self.payloads.len()
    }

    /// End the current step and discard all transient payloads.
    pub fn end_step(&mut self) {
        self.payloads.clear();
    }
}
