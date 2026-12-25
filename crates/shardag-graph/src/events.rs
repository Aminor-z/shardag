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
use std::borrow::Borrow;
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::Arc;

use crate::task::{TaskId, TaskOutput};

/// Strongly-typed static event topic carrying `(event, key)` and payload type `T`.
pub struct EventTopic<T> {
    event: &'static str,
    key: &'static str,
    _marker: PhantomData<fn() -> T>,
}

impl<T> EventTopic<T> {
    #[inline]
    pub const fn new(event: &'static str, key: &'static str) -> Self {
        Self {
            event,
            key,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn event(self) -> &'static str {
        self.event
    }

    #[inline]
    pub const fn key(self) -> &'static str {
        self.key
    }
}

impl<T> Clone for EventTopic<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for EventTopic<T> {}

impl<T> std::fmt::Debug for EventTopic<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventTopic")
            .field("event", &self.event)
            .field("key", &self.key)
            .field("type", &std::any::type_name::<T>())
            .finish()
    }
}

impl<T> PartialEq for EventTopic<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.event == other.event && self.key == other.key
    }
}

impl<T> Eq for EventTopic<T> {}

impl<T> std::hash::Hash for EventTopic<T> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.event.hash(state);
        self.key.hash(state);
    }
}

trait EventKeyRef {
    fn key_pair(&self) -> (&str, &str);
}

impl PartialEq for dyn EventKeyRef + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.key_pair() == other.key_pair()
    }
}

impl Eq for dyn EventKeyRef + '_ {}

impl Hash for dyn EventKeyRef + '_ {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key_pair().hash(state);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct EventStoreKey(String, String);

impl EventKeyRef for EventStoreKey {
    #[inline]
    fn key_pair(&self) -> (&str, &str) {
        (&self.0, &self.1)
    }
}

impl EventKeyRef for (&str, &str) {
    #[inline]
    fn key_pair(&self) -> (&str, &str) {
        *self
    }
}

impl<'a> Borrow<dyn EventKeyRef + 'a> for EventStoreKey {
    #[inline]
    fn borrow(&self) -> &(dyn EventKeyRef + 'a) {
        self
    }
}

/// Static event storage: `(event, key) -> TaskId -> payload`.
///
/// One instance is created per DAG run and discarded when the step completes.
/// Exposed as `pub` for `shardag-exec` plumbing.
#[derive(Default)]
pub struct EventStore {
    values: HashMap<EventStoreKey, BTreeMap<TaskId, TaskOutput>>,
    entry_count: usize,
}

impl EventStore {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(
        &mut self,
        event: &str,
        key: &str,
        producer: TaskId,
        value: TaskOutput,
    ) -> Option<TaskOutput> {
        // Tradeoff: single lookup hashes once on hit (avoiding String allocs);
        // first-time insert hashes twice because HashMap::entry requires owned keys.
        let lookup: &dyn EventKeyRef = &(event, key);
        if let Some(by_producer) = self.values.get_mut(lookup) {
            let prev = by_producer.insert(producer, value);
            if prev.is_none() {
                self.entry_count += 1;
            }
            prev
        } else {
            let mut by_producer = BTreeMap::new();
            by_producer.insert(producer, value);
            self.values.insert(
                EventStoreKey(event.to_string(), key.to_string()),
                by_producer,
            );
            self.entry_count += 1;
            None
        }
    }

    #[inline]
    pub fn get(&self, event: &str, key: &str) -> Option<&BTreeMap<TaskId, TaskOutput>> {
        let lookup: &dyn EventKeyRef = &(event, key);
        self.values.get(lookup)
    }

    /// Clear all stored events (retaining map capacity for reuse) so a reused
    /// `EventStore` does not grow unboundedly.
    pub fn clear(&mut self) {
        self.values.clear();
        self.entry_count = 0;
    }

    /// Total number of `(event, key, producer)` entries currently stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.entry_count
    }

    /// Returns `true` when no event payloads are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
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
    #[inline]
    pub const fn id(self) -> u32 {
        self.id
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Strongly-typed wrapper over a generation-checked dynamic [`SymbolHandle`].
pub struct TypedSymbol<T> {
    handle: SymbolHandle,
    _marker: PhantomData<fn() -> T>,
}

impl<T> TypedSymbol<T> {
    #[inline]
    pub const fn new(handle: SymbolHandle) -> Self {
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn handle(self) -> SymbolHandle {
        self.handle
    }

    #[inline]
    pub const fn id(self) -> u32 {
        self.handle.id()
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        self.handle.generation()
    }
}

impl<T> Clone for TypedSymbol<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for TypedSymbol<T> {}

impl<T> std::fmt::Debug for TypedSymbol<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedSymbol")
            .field("handle", &self.handle)
            .field("type", &std::any::type_name::<T>())
            .finish()
    }
}

impl<T> PartialEq for TypedSymbol<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.handle == other.handle
    }
}

impl<T> Eq for TypedSymbol<T> {}

impl<T> std::hash::Hash for TypedSymbol<T> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.handle.hash(state);
    }
}

/// Recoverable errors returned by [`EventBus`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EventBusError {
    /// Interner capacity was 0 or exceeded `u32::MAX`.
    InvalidCapacity,
    /// Interner table reached its configured capacity ceiling.
    CapacityExceeded,
    /// Current step's new-key quota is exhausted; caller should defer deterministically.
    NewKeyQuotaExceeded,
    /// Handle refers to a key that was reaped or recycled.
    StaleSymbol { id: u32, generation: u32 },
    /// Handle id does not exist in the interner table.
    UnknownSymbol { id: u32 },
    /// Payload stored under `id` does not match the requested type.
    TypeMismatch { id: u32 },
}

impl std::fmt::Display for EventBusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EventBusError::InvalidCapacity => {
                write!(f, "event bus capacity must be within 1..=u32::MAX")
            }
            EventBusError::CapacityExceeded => write!(f, "event bus capacity exceeded"),
            EventBusError::NewKeyQuotaExceeded => {
                write!(f, "event bus new-key quota exceeded for this step")
            }
            EventBusError::StaleSymbol { id, generation } => {
                write!(f, "dynamic key {id} generation {generation} is stale")
            }
            EventBusError::UnknownSymbol { id } => write!(f, "unknown dynamic key id {id}"),
            EventBusError::TypeMismatch { id } => {
                write!(f, "dynamic key {id} payload type mismatch")
            }
        }
    }
}

impl std::error::Error for EventBusError {}

struct KeyEntry {
    name: Option<Arc<str>>,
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
    live_ids: std::collections::BTreeSet<u32>,
    free: Vec<u32>,
    /// Conservative lower bound on `last_used_step` across live keys.
    min_last_used_step: u64,
    new_this_step: usize,
    deferred: usize,
    reaped: u64,
    payloads: Vec<BTreeMap<TaskId, Arc<dyn Any + Send + Sync>>>,
    dirty: Vec<u32>,
}

impl EventBus {
    /// Create a new bounded event bus.
    ///
    /// # Errors
    /// Returns [`EventBusError::InvalidCapacity`] when `capacity == 0` or `capacity > u32::MAX`.
    pub fn new(
        capacity: usize,
        max_new_keys_per_step: usize,
        ttl_steps: u64,
    ) -> Result<Self, EventBusError> {
        if capacity == 0 || capacity > u32::MAX as usize {
            return Err(EventBusError::InvalidCapacity);
        }
        Ok(EventBus {
            capacity,
            max_new_keys_per_step,
            ttl_steps,
            step: 0,
            symbols: HashMap::new(),
            keys: Vec::new(),
            live_ids: std::collections::BTreeSet::new(),
            free: Vec::new(),
            min_last_used_step: u64::MAX,
            new_this_step: 0,
            deferred: 0,
            reaped: 0,
            payloads: Vec::new(),
            dirty: Vec::new(),
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn max_new_keys_per_step(&self) -> usize {
        self.max_new_keys_per_step
    }

    #[inline]
    pub fn ttl_steps(&self) -> u64 {
        self.ttl_steps
    }

    /// Number of currently live keys.
    #[inline]
    pub fn live_keys(&self) -> usize {
        self.live_ids.len()
    }

    /// Number of keys newly interned during the current step.
    #[inline]
    pub fn new_keys_this_step(&self) -> usize {
        self.new_this_step
    }

    /// Number of intern requests rejected due to quota or capacity.
    #[inline]
    pub fn deferred(&self) -> usize {
        self.deferred
    }

    /// Total number of keys reaped by TTL expiration.
    #[inline]
    pub fn reaped(&self) -> u64 {
        self.reaped
    }

    #[inline]
    pub fn step(&self) -> u64 {
        self.step
    }

    fn clear_payloads(&mut self) {
        for id in self.dirty.drain(..) {
            if let Some(bucket) = self.payloads.get_mut(id as usize) {
                bucket.clear();
            }
        }
    }

    /// Advance to `step`, clear previous payloads, and reap expired keys in
    /// deterministic id order.
    ///
    /// Calling with `step <= self.step` is a strict no-op (transient payloads
    /// and per-step new-key quotas are preserved).
    /// Reaped slots whose `generation` has reached `u32::MAX` are permanently
    /// retired so stale handles can never alias a newly interned symbol.
    pub fn begin_step(&mut self, step: u64) {
        if step <= self.step {
            return;
        }
        self.step = step;
        self.new_this_step = 0;
        self.clear_payloads();
        if self.live_keys() == 0 {
            self.min_last_used_step = u64::MAX;
            return;
        }
        let ttl = self.ttl_steps;
        if ttl == u64::MAX || step.saturating_sub(self.min_last_used_step) <= ttl {
            return;
        }
        let keys = &mut self.keys;
        let symbols = &mut self.symbols;
        let free = &mut self.free;
        let reaped = &mut self.reaped;
        let mut new_min = u64::MAX;
        self.live_ids.retain(|&id| {
            let entry = &mut keys[id as usize];
            if step.saturating_sub(entry.last_used_step) > ttl {
                entry.live = false;
                if let Some(name) = entry.name.take() {
                    symbols.remove(&name);
                }
                if entry.generation != u32::MAX {
                    entry.generation += 1;
                    free.push(id);
                }
                *reaped += 1;
                false
            } else {
                new_min = new_min.min(entry.last_used_step);
                true
            }
        });
        self.min_last_used_step = new_min;
    }

    /// Intern a dynamic key, enforcing per-step new-key quota and total capacity.
    ///
    /// Note: `intern` and `publish` refresh the key's TTL (`last_used_step`);
    /// `read` does not.
    pub fn intern(&mut self, key: &str) -> Result<SymbolHandle, EventBusError> {
        if let Some(handle) = self.symbols.get(key).copied() {
            self.keys[handle.id as usize].last_used_step = self.step;
            return Ok(handle);
        }
        if self.new_this_step >= self.max_new_keys_per_step {
            return Err(self.defer_quota());
        }
        if self.live_keys() >= self.capacity {
            return Err(self.defer_capacity());
        }
        let name: Arc<str> = Arc::from(key);
        let (id, generation) = if let Some(id) = self.free.pop() {
            let entry = &mut self.keys[id as usize];
            let generation = entry.generation.max(1);
            entry.name = Some(Arc::clone(&name));
            entry.generation = generation;
            entry.last_used_step = self.step;
            entry.live = true;
            (id, generation)
        } else {
            let Ok(id) = u32::try_from(self.keys.len()) else {
                return Err(self.defer_capacity());
            };
            self.keys.push(KeyEntry {
                name: Some(Arc::clone(&name)),
                generation: 1,
                last_used_step: self.step,
                live: true,
            });
            self.payloads.push(BTreeMap::new());
            (id, 1)
        };
        let handle = SymbolHandle { id, generation };
        self.live_ids.insert(id);
        self.min_last_used_step = self.min_last_used_step.min(self.step);
        self.symbols.insert(name, handle);
        self.new_this_step += 1;
        Ok(handle)
    }

    /// Resolve a live handle back to its string key.
    pub fn name(&self, handle: SymbolHandle) -> Result<&str, EventBusError> {
        self.check(handle)?;
        self.keys[handle.id as usize]
            .name
            .as_deref()
            .ok_or_else(|| Self::stale_symbol(handle))
    }

    #[cold]
    #[inline(never)]
    fn unknown_symbol(id: u32) -> EventBusError {
        EventBusError::UnknownSymbol { id }
    }

    #[cold]
    #[inline(never)]
    fn type_mismatch(id: u32) -> EventBusError {
        EventBusError::TypeMismatch { id }
    }

    #[cold]
    #[inline(never)]
    fn stale_symbol(handle: SymbolHandle) -> EventBusError {
        EventBusError::StaleSymbol {
            id: handle.id,
            generation: handle.generation,
        }
    }

    #[cold]
    #[inline(never)]
    fn defer_quota(&mut self) -> EventBusError {
        self.deferred = self.deferred.saturating_add(1);
        EventBusError::NewKeyQuotaExceeded
    }

    #[cold]
    #[inline(never)]
    fn defer_capacity(&mut self) -> EventBusError {
        self.deferred = self.deferred.saturating_add(1);
        EventBusError::CapacityExceeded
    }

    #[inline]
    fn check(&self, handle: SymbolHandle) -> Result<(), EventBusError> {
        let entry = self
            .keys
            .get(handle.id as usize)
            .ok_or_else(|| Self::unknown_symbol(handle.id))?;
        if !entry.live || entry.generation != handle.generation {
            return Err(Self::stale_symbol(handle));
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
        let idx = handle.id as usize;
        self.keys[idx].last_used_step = self.step;
        let bucket = &mut self.payloads[idx];
        if bucket.is_empty() {
            self.dirty.push(handle.id);
        }
        bucket.insert(producer, Arc::new(value));
        Ok(())
    }

    /// Read all payloads published for `handle` in deterministic `TaskId` order.
    pub fn read<T: Any + Send + Sync>(
        &self,
        handle: SymbolHandle,
    ) -> Result<Vec<(TaskId, Arc<T>)>, EventBusError> {
        self.check(handle)?;
        let values = &self.payloads[handle.id as usize];
        if values.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(values.len());
        for (producer, value) in values {
            let typed = Arc::clone(value)
                .downcast::<T>()
                .map_err(|_| Self::type_mismatch(handle.id))?;
            out.push((*producer, typed));
        }
        Ok(out)
    }

    /// Intern a dynamic key and wrap it in a [`TypedSymbol<T>`].
    ///
    /// Note: type safety is enforced at read time (`TypeMismatch`), not per key
    /// at intern time; callers must not intern the same key string with two
    /// different payload types.
    #[inline]
    pub fn intern_typed<T>(&mut self, key: &str) -> Result<TypedSymbol<T>, EventBusError> {
        self.intern(key).map(TypedSymbol::new)
    }

    /// Publish a strongly-typed payload for `(symbol, producer)`.
    #[inline]
    pub fn publish_typed<T: Any + Send + Sync>(
        &mut self,
        symbol: TypedSymbol<T>,
        producer: TaskId,
        value: T,
    ) -> Result<(), EventBusError> {
        self.publish(symbol.handle(), producer, value)
    }

    /// Read all strongly-typed payloads published for `symbol` in deterministic `TaskId` order.
    #[inline]
    pub fn read_typed<T: Any + Send + Sync>(
        &self,
        symbol: TypedSymbol<T>,
    ) -> Result<Vec<(TaskId, Arc<T>)>, EventBusError> {
        self.read::<T>(symbol.handle())
    }

    /// Number of distinct symbol keys with payloads published in the current step.
    #[inline]
    pub fn published_count(&self) -> usize {
        self.dirty.len()
    }

    /// End the current step and discard all transient payloads.
    #[inline]
    pub fn end_step(&mut self) {
        self.clear_payloads();
    }
}
