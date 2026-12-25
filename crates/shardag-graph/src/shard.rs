//! Generic shard planning for deterministic parallel stages.
//!
//! A shard is a stable range of logical items. Shard boundaries depend only
//! on the item count, the state shard size and the caller's worker budget — never
//! on which worker happens to pick the range. Results therefore merge by shard
//! index instead of completion order.

use std::sync::atomic::{AtomicU64, Ordering};

/// Number of shard items a worker should see on a busy stage.
pub const SHARD_ITEMS_PER_WORKER: u32 = 4;
/// Default compiled slot ceiling for an automatically registered sharded task.
pub const DEFAULT_SHARD_TASKS: usize = 64;

/// Stable shard layout for a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardLayout {
    total: u32,
    shard_len: u32,
}

impl ShardLayout {
    /// Build a layout with a fixed shard length.
    ///
    /// A total of zero is valid and produces zero shards; `shard_len` must be
    /// non-zero so range arithmetic never divides by zero.
    #[inline]
    pub fn new(total: u32, shard_len: u32) -> Self {
        assert!(shard_len > 0, "shard_len must be > 0");
        Self { total, shard_len }
    }

    /// Derive a shard layout from a state shard size and a worker budget.
    pub fn auto(total: u32, state_shard_len: u32, workers: u32) -> Self {
        let state_shard_len = state_shard_len.max(1);
        let state_shards = total.div_ceil(state_shard_len);
        let target_items = state_shards
            .min(workers.max(1).saturating_mul(SHARD_ITEMS_PER_WORKER))
            .max(1);
        let span = state_shards.div_ceil(target_items).max(1);
        let shard_len = u64::from(state_shard_len)
            .saturating_mul(u64::from(span))
            .min(u64::from(total.max(1)))
            .max(1) as u32;
        Self { total, shard_len }
    }

    /// Derive one stable shard per available worker, capped by item count.
    pub fn auto_shards(total: u32, workers: u32) -> Self {
        let shard_count = total.min(workers.max(1)).max(1);
        let shard_len = total.div_ceil(shard_count).max(1);
        Self::new(total, shard_len)
    }

    #[inline]
    pub fn total(&self) -> u32 {
        self.total
    }

    #[inline]
    pub fn shard_len(&self) -> u32 {
        self.shard_len
    }

    #[inline]
    pub fn shard_count(&self) -> u32 {
        self.total.div_ceil(self.shard_len)
    }

    /// Return the stable range for `index`, or `None` for an out-of-range shard.
    #[inline]
    pub fn range(&self, index: u32) -> Option<ShardRange> {
        let start = index.checked_mul(self.shard_len)?;
        if start >= self.total {
            return None;
        }
        let end = start.saturating_add(self.shard_len).min(self.total);
        Some(ShardRange { index, start, end })
    }

    /// Iterate all ranges in stable order.
    pub fn ranges(&self) -> impl Iterator<Item = ShardRange> + '_ {
        let mut index = 0u32;
        let mut start = 0u32;
        std::iter::from_fn(move || {
            if start >= self.total {
                return None;
            }
            let end = start.saturating_add(self.shard_len).min(self.total);
            let range = ShardRange { index, start, end };
            index += 1;
            start = end;
            Some(range)
        })
    }
}

/// A per-step range decision produced by a lower-layer system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangePlan {
    layout: ShardLayout,
}

impl RangePlan {
    /// Build a plan for `total` items bounded by `slot_ceiling` and `workers`.
    pub fn new(total: u32, slot_ceiling: usize, workers: usize) -> Self {
        let slots = slot_ceiling.max(1).min(u32::MAX as usize) as u32;
        let worker_target = (workers.max(1) as u64)
            .saturating_mul(u64::from(SHARD_ITEMS_PER_WORKER))
            .min(u64::from(slots)) as u32;
        let target = worker_target.max(1);
        let shard_len = if total == 0 {
            1
        } else {
            total.div_ceil(target).max(1)
        };
        Self {
            layout: ShardLayout::new(total, shard_len),
        }
    }

    #[inline]
    pub fn from_layout(layout: ShardLayout) -> Self {
        Self { layout }
    }

    #[inline]
    pub fn layout(self) -> ShardLayout {
        self.layout
    }

    #[inline]
    pub fn total(self) -> u32 {
        self.layout.total()
    }

    #[inline]
    pub fn active_shards(self) -> u32 {
        self.layout.shard_count()
    }

    #[inline]
    pub fn is_active(self, index: u32) -> bool {
        index < self.active_shards()
    }

    pub fn ranges(self) -> Vec<ShardRange> {
        self.layout.ranges().collect()
    }
}

/// A stable half-open range of logical items.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardRange {
    /// Merge key. Always the shard's position in [`ShardLayout`].
    pub index: u32,
    pub start: u32,
    pub end: u32,
}

impl ShardRange {
    #[inline]
    pub fn len(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

/// A disjoint mutable range over a single slice.
pub struct RangeSlice<'a, T> {
    ptr: std::ptr::NonNull<T>,
    len: usize,
    range: ShardRange,
    _marker: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: `RangeSlice::split` yields distinct non-overlapping subranges of the
// same allocation, and `_marker` ties their lifetime to the borrowed slice.
unsafe impl<T: Send> Send for RangeSlice<'_, T> {}
unsafe impl<T: Sync> Sync for RangeSlice<'_, T> {}

impl<'a, T> RangeSlice<'a, T> {
    /// Split `slice` according to `layout`. Empty ranges are omitted.
    pub fn split(slice: &'a mut [T], layout: ShardLayout) -> Vec<Self> {
        let total = (layout.total() as usize).min(slice.len());
        let base = slice.as_mut_ptr();
        layout
            .ranges()
            .take_while(|range| range.start < total as u32)
            .map(|range| {
                let start = range.start as usize;
                let end = (range.end as usize).min(total);
                let clamped = ShardRange {
                    index: range.index,
                    start: range.start,
                    end: end as u32,
                };
                Self {
                    // SAFETY: non-empty subrange inside `slice`, disjoint by construction.
                    ptr: unsafe { std::ptr::NonNull::new_unchecked(base.add(start)) },
                    len: end - start,
                    range: clamped,
                    _marker: std::marker::PhantomData,
                }
            })
            .collect()
    }

    #[inline]
    pub fn range(&self) -> ShardRange {
        self.range
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: source slice outlives this range and sibling ranges are disjoint.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `&mut self` guarantees exclusive access to this disjoint subrange.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> std::fmt::Debug for RangeSlice<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RangeSlice")
            .field("range", &self.range)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

/// Monotonic `u64`-backed shard cursor for work-stealing claims.
#[derive(Debug)]
pub struct ShardCursor {
    spec: ShardLayout,
    next: AtomicU64,
}

impl ShardCursor {
    #[inline]
    pub fn new(spec: ShardLayout) -> Self {
        Self {
            spec,
            next: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn spec(&self) -> ShardLayout {
        self.spec
    }

    #[inline]
    pub fn reset(&mut self, spec: ShardLayout) {
        self.spec = spec;
        self.next = AtomicU64::new(0);
    }

    #[inline]
    pub fn claim(&self) -> Option<ShardRange> {
        let index = self.next.fetch_add(1, Ordering::Relaxed);
        if index > u64::from(u32::MAX) {
            return None;
        }
        self.spec.range(index as u32)
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct Padded<T>(T);

/// Shared, resettable shard claimer for a group of long-lived work tasks.
#[derive(Debug)]
pub struct ShardClaimer {
    spec: AtomicU64,
    next: Padded<AtomicU64>,
}

impl ShardClaimer {
    #[inline]
    pub fn new(spec: ShardLayout) -> Self {
        Self {
            spec: AtomicU64::new(Self::pack(spec)),
            next: Padded(AtomicU64::new(0)),
        }
    }

    #[inline]
    fn pack(spec: ShardLayout) -> u64 {
        (u64::from(spec.total) << 32) | u64::from(spec.shard_len)
    }

    #[inline]
    fn unpack(bits: u64) -> ShardLayout {
        ShardLayout::new((bits >> 32) as u32, (bits & u64::from(u32::MAX)) as u32)
    }

    #[inline]
    pub fn spec(&self) -> ShardLayout {
        Self::unpack(self.spec.load(Ordering::Acquire))
    }

    /// Install a new layout and restart the claim sequence at a step boundary.
    ///
    /// Callers must synchronize `reset` against concurrent `claim` calls (for
    /// example via a step barrier); calling both simultaneously can pair the
    /// previous layout with newly reset shard indices (`0, 1, ...`).
    #[inline]
    pub fn reset(&self, spec: ShardLayout) {
        self.next.0.store(0, Ordering::Release);
        self.spec.store(Self::pack(spec), Ordering::Release);
    }

    /// Claim the next shard. `None` means every shard has been claimed.
    #[inline]
    pub fn claim(&self) -> Option<ShardRange> {
        let spec = self.spec();
        let index = self.next.0.fetch_add(1, Ordering::Acquire);
        if index > u64::from(u32::MAX) {
            return None;
        }
        spec.range(index as u32)
    }
}

/// A borrowed per-shard view with a cheap emptiness check.
pub trait ShardView {
    fn is_empty(&self) -> bool;
}

/// A data product that can be read shard by shard.
pub trait Sharded {
    type View<'a>: ShardView
    where
        Self: 'a;

    fn shard_count(&self) -> u32;

    fn view(&self, index: u32) -> Option<Self::View<'_>>;
}

impl<T> ShardView for ShardColumnsView<'_, T> {
    #[inline]
    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl<T> Sharded for ShardColumns<T> {
    type View<'a>
        = ShardColumnsView<'a, T>
    where
        Self: 'a;

    #[inline]
    fn shard_count(&self) -> u32 {
        self.layout.shard_count()
    }

    #[inline]
    fn view(&self, index: u32) -> Option<Self::View<'_>> {
        ShardColumns::view(self, index)
    }
}

/// Column-wise partitioned input for a sharded stage.
#[derive(Clone, Debug)]
pub struct ShardColumns<T> {
    layout: ShardLayout,
    ordinals: Vec<u32>,
    values: Vec<T>,
    offsets: Vec<u32>,
}

/// Hard upper bound on shard-table allocations to prevent OOM aborts from
/// extreme layouts such as `ShardLayout::new(u32::MAX, 1)`.
const MAX_SHARD_TABLE_LEN: usize = 16 * 1024 * 1024;

impl<T> ShardColumns<T> {
    pub fn new(layout: ShardLayout) -> Self {
        let shard_count = layout.shard_count() as usize;
        assert!(
            shard_count <= MAX_SHARD_TABLE_LEN,
            "shard_count {shard_count} exceeds allocation limit {MAX_SHARD_TABLE_LEN}"
        );
        let offsets_len = shard_count + 1;
        let offsets = vec![0; offsets_len];
        Self {
            layout,
            ordinals: Vec::new(),
            values: Vec::new(),
            offsets,
        }
    }

    /// Partition `(slot, ordinal, value)` entries by owner slot while preserving
    /// ordinal order inside each shard. Out-of-range slots clamp to the last shard.
    pub fn partition<I>(layout: ShardLayout, entries: I) -> Result<Self, ShardLayoutError>
    where
        I: IntoIterator<Item = (u32, u32, T)>,
    {
        let shard_count = layout.shard_count();
        if shard_count == 0 {
            return Err(ShardLayoutError::Empty);
        }
        let shard_count_usize = shard_count as usize;
        if shard_count_usize > MAX_SHARD_TABLE_LEN {
            return Err(ShardLayoutError::Overflow);
        }
        let offsets_len = shard_count_usize + 1;
        let shard_len = layout.shard_len();
        let total = layout.total();
        let last_shard = shard_count - 1;
        let iter = entries.into_iter();
        let cap = iter.size_hint().0.min(1 << 20);
        // Reuse a single `offsets` table to count entries in slots `1..=shard_count`
        // before prefix-summing in place (avoids allocating a second `counts` array).
        let mut offsets = vec![0u32; offsets_len];
        let mut ordinals = Vec::with_capacity(cap);
        let mut values = Vec::with_capacity(cap);
        enum Spill<T> {
            Buckets(Vec<Vec<(u32, T)>>),
            Flat(Vec<(u32, u32, T)>),
        }
        let mut spill_state: Option<Spill<T>> = None;
        let mut prev_key: Option<(u32, u32)> = None;
        let mut total_items = 0usize;
        for (slot, ordinal, value) in iter {
            if total_items >= u32::MAX as usize {
                return Err(ShardLayoutError::Overflow);
            }
            let index = if slot >= total {
                last_shard
            } else {
                slot / shard_len
            };
            offsets[index as usize + 1] += 1;
            total_items += 1;
            if let Some(ref mut spill) = spill_state {
                match spill {
                    Spill::Buckets(buckets) => buckets[index as usize].push((ordinal, value)),
                    Spill::Flat(flat) => flat.push((index, ordinal, value)),
                }
                continue;
            }
            let key = (index, ordinal);
            if prev_key.is_some_and(|prev| key < prev) {
                // First out-of-order item: use flat sort when `shard_count` is large
                // relative to the seen prefix to avoid allocating millions of empty buckets.
                let use_flat = shard_count_usize > total_items.saturating_mul(4).max(1024);
                let mut ord_drain = ordinals.drain(..);
                let mut val_drain = values.drain(..);
                if use_flat {
                    let mut flat = Vec::with_capacity(total_items);
                    let mut remaining = total_items - 1;
                    for (shard_idx, &count) in offsets[1..].iter().enumerate() {
                        if remaining == 0 {
                            break;
                        }
                        let already = if shard_idx == index as usize {
                            count - 1
                        } else {
                            count
                        } as usize;
                        if already == 0 {
                            continue;
                        }
                        for _ in 0..already {
                            flat.push((
                                shard_idx as u32,
                                ord_drain.next().expect("ordinals match counts"),
                                val_drain.next().expect("values match counts"),
                            ));
                        }
                        remaining -= already;
                    }
                    drop(ord_drain);
                    drop(val_drain);
                    flat.push((index, ordinal, value));
                    spill_state = Some(Spill::Flat(flat));
                } else {
                    let mut buckets: Vec<Vec<(u32, T)>> =
                        (0..shard_count_usize).map(|_| Vec::new()).collect();
                    let mut remaining = total_items - 1;
                    for (shard_idx, &count) in offsets[1..].iter().enumerate() {
                        if remaining == 0 {
                            break;
                        }
                        let already = if shard_idx == index as usize {
                            count - 1
                        } else {
                            count
                        } as usize;
                        if already > 0 {
                            let bucket = &mut buckets[shard_idx];
                            bucket.reserve(already);
                            for _ in 0..already {
                                bucket.push((
                                    ord_drain.next().expect("ordinals match counts"),
                                    val_drain.next().expect("values match counts"),
                                ));
                            }
                            remaining -= already;
                        }
                    }
                    drop(ord_drain);
                    drop(val_drain);
                    buckets[index as usize].push((ordinal, value));
                    spill_state = Some(Spill::Buckets(buckets));
                }
            } else {
                prev_key = Some(key);
                ordinals.push(ordinal);
                values.push(value);
            }
        }

        for i in 0..shard_count_usize {
            offsets[i + 1] += offsets[i];
        }
        if let Some(spill) = spill_state {
            ordinals.reserve(total_items);
            values.reserve(total_items);
            match spill {
                Spill::Buckets(buckets) => {
                    for mut bucket in buckets {
                        if bucket.len() > 1 && !bucket.is_sorted_by_key(|(ordinal, _)| *ordinal) {
                            bucket.sort_by_key(|(ordinal, _)| *ordinal);
                        }
                        for (ordinal, value) in bucket {
                            ordinals.push(ordinal);
                            values.push(value);
                        }
                    }
                }
                Spill::Flat(mut flat) => {
                    flat.sort_by_key(|&(shard_idx, ordinal, _)| (shard_idx, ordinal));
                    for (_, ordinal, value) in flat {
                        ordinals.push(ordinal);
                        values.push(value);
                    }
                }
            }
        }
        Ok(Self {
            layout,
            ordinals,
            values,
            offsets,
        })
    }

    /// Build columns directly from values already ordered `0..layout.total()`
    /// without allocating a second backing vector.
    pub(crate) fn from_sequential(
        layout: ShardLayout,
        values: Vec<T>,
    ) -> Result<Self, ShardLayoutError> {
        let shard_count = layout.shard_count() as usize;
        if shard_count > MAX_SHARD_TABLE_LEN {
            return Err(ShardLayoutError::Overflow);
        }
        let total = values.len();
        if total != layout.total() as usize {
            return Err(ShardLayoutError::LengthMismatch {
                len: total,
                expected: layout.total(),
            });
        }
        if shard_count == 0 {
            return Ok(Self::new(layout));
        }
        let shard_len = layout.shard_len() as usize;
        let mut offsets = Vec::with_capacity(shard_count + 1);
        offsets.push(0u32);
        for i in 0..shard_count {
            offsets.push((i + 1).saturating_mul(shard_len).min(total) as u32);
        }
        let ordinals = (0..total as u32).collect();
        Ok(Self {
            layout,
            ordinals,
            values,
            offsets,
        })
    }

    #[inline]
    pub fn layout(&self) -> ShardLayout {
        self.layout
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub fn ordinals(&self) -> &[u32] {
        &self.ordinals
    }

    #[inline]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    #[inline]
    pub fn view(&self, index: u32) -> Option<ShardColumnsView<'_, T>> {
        if index >= self.layout.shard_count() {
            return None;
        }
        let start = self.offsets[index as usize] as usize;
        let end = self.offsets[index as usize + 1] as usize;
        let range_start = index * self.layout.shard_len();
        let range_end = range_start
            .saturating_add(self.layout.shard_len())
            .min(self.layout.total());
        Some(ShardColumnsView {
            range: ShardRange {
                index,
                start: range_start,
                end: range_end,
            },
            ordinals: &self.ordinals[start..end],
            values: &self.values[start..end],
        })
    }

    pub fn views(&self) -> impl Iterator<Item = ShardColumnsView<'_, T>> + '_ {
        (0..self.layout.shard_count()).filter_map(|index| self.view(index))
    }

    /// Flatten entries and restore the caller's original ordinal order.
    pub fn into_ordered_entries(self) -> Vec<(u32, T)> {
        let mut entries = self
            .ordinals
            .into_iter()
            .zip(self.values)
            .collect::<Vec<_>>();
        entries.sort_by_key(|(ordinal, _)| *ordinal);
        entries
    }
}

/// Borrowed, contiguous slice of one shard's columns.
#[derive(Clone, Copy, Debug)]
pub struct ShardColumnsView<'a, T> {
    range: ShardRange,
    ordinals: &'a [u32],
    values: &'a [T],
}

impl<'a, T> ShardColumnsView<'a, T> {
    #[inline]
    pub fn range(&self) -> ShardRange {
        self.range
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub fn ordinals(&self) -> &'a [u32] {
        self.ordinals
    }

    #[inline]
    pub fn values(&self) -> &'a [T] {
        self.values
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<(u32, &'a T)> {
        let ordinal = *self.ordinals.get(index)?;
        let value = self.values.get(index)?;
        Some((ordinal, value))
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (u32, &'a T)> + '_ {
        self.ordinals.iter().copied().zip(self.values.iter())
    }
}

/// Result of one independently executed shard.
pub type ShardPart<T> = (ShardRange, T);

/// Ordered output slots for a sharded stage, with completeness checks.
#[derive(Debug)]
pub struct ShardParts<T> {
    spec: ShardLayout,
    shards: Vec<Option<T>>,
}

impl<T> ShardParts<T> {
    pub fn new(spec: ShardLayout) -> Self {
        Self::try_new(spec).unwrap_or_else(|_| {
            panic!(
                "shard_count {} exceeds allocation limit {MAX_SHARD_TABLE_LEN}",
                spec.shard_count()
            )
        })
    }

    /// Fallible constructor returning [`ShardLayoutError::Overflow`] if
    /// `spec.shard_count()` exceeds the shard-table allocation limit.
    pub fn try_new(spec: ShardLayout) -> Result<Self, ShardLayoutError> {
        let shard_count = spec.shard_count() as usize;
        if shard_count > MAX_SHARD_TABLE_LEN {
            return Err(ShardLayoutError::Overflow);
        }
        Ok(Self {
            spec,
            shards: (0..shard_count).map(|_| None).collect(),
        })
    }

    #[inline]
    pub fn spec(&self) -> ShardLayout {
        self.spec
    }

    #[inline]
    pub fn insert(&mut self, shard: ShardPart<T>) -> Result<(), ShardLayoutError> {
        let (range, value) = shard;
        let slot = range.index as usize;
        let Some(expected) = self.spec.range(range.index) else {
            return Err(ShardLayoutError::OutOfRange {
                shard: range.index,
                total: self.spec.shard_count(),
            });
        };
        if expected != range {
            return Err(ShardLayoutError::InvalidRange {
                shard: range.index,
                start: range.start,
                end: range.end,
            });
        }
        let dest = &mut self.shards[slot];
        if dest.is_some() {
            return Err(ShardLayoutError::Duplicate { shard: range.index });
        }
        *dest = Some(value);
        Ok(())
    }

    /// Consume the shards and return values in stable shard order.
    pub fn finish(self) -> Result<Vec<T>, ShardLayoutError> {
        let mut out = Vec::with_capacity(self.shards.len());
        for (index, shard) in self.shards.into_iter().enumerate() {
            let Some(value) = shard else {
                return Err(ShardLayoutError::Missing {
                    shard: index as u32,
                });
            };
            out.push(value);
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShardLayoutError {
    Empty,
    Missing { shard: u32 },
    Duplicate { shard: u32 },
    OutOfRange { shard: u32, total: u32 },
    LengthMismatch { len: usize, expected: u32 },
    InvalidRange { shard: u32, start: u32, end: u32 },
    Overflow,
}

impl std::fmt::Display for ShardLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "shard layout has no shards"),
            Self::Missing { shard } => write!(f, "shard {shard} has no result"),
            Self::Duplicate { shard } => write!(f, "shard {shard} was submitted twice"),
            Self::OutOfRange { shard, total } => {
                write!(f, "shard {shard} is outside total {total}")
            }
            Self::LengthMismatch { len, expected } => {
                write!(
                    f,
                    "input length {len} does not match layout total {expected}"
                )
            }
            Self::InvalidRange { shard, start, end } => {
                write!(
                    f,
                    "shard {shard} range [{start}..{end}) does not match layout"
                )
            }
            Self::Overflow => write!(
                f,
                "shard layout exceeded allocation limit ({MAX_SHARD_TABLE_LEN} shards) or u32::MAX entries"
            ),
        }
    }
}

impl std::error::Error for ShardLayoutError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_matches_work_claim_rule() {
        assert_eq!(ShardLayout::auto(0, 1024, 8), ShardLayout::new(0, 1));
        let spec = ShardLayout::auto(1_000_000, 1024, 8);
        assert_eq!(spec.shard_len(), 31 * 1024);
        assert_eq!(spec.shard_count(), 1_000_000u32.div_ceil(31 * 1024));
        assert_eq!(spec.shard_len() % 1024, 0);
        assert_eq!(ShardLayout::auto(10, 4, 8).shard_len(), 4);
    }

    #[test]
    fn ranges_cover_every_item_once_and_are_stable() {
        let spec = ShardLayout::new(10, 3);
        let ranges = spec.ranges().collect::<Vec<_>>();
        assert_eq!(ranges.iter().map(ShardRange::len).sum::<u32>(), 10);
        assert_eq!(ranges.len(), 4);
        assert!(spec.range(4).is_none());
    }

    #[test]
    fn auto_shards_follows_workers_and_item_count() {
        let spec = ShardLayout::auto_shards(125, 8);
        assert_eq!(spec.shard_count(), 8);
        assert_eq!(spec.shard_len(), 16);
        assert_eq!(spec.ranges().last().unwrap().end, 125);

        let small = ShardLayout::auto_shards(5, 8);
        assert_eq!(small.shard_count(), 5);
        assert_eq!(small.shard_len(), 1);

        let empty = ShardLayout::auto_shards(0, 8);
        assert_eq!(empty.shard_count(), 0);
    }

    #[test]
    fn cursor_and_claimer_distribute_every_range_once() {
        let cursor = ShardCursor::new(ShardLayout::new(11, 2));
        let mut claimed = Vec::new();
        while let Some(range) = cursor.claim() {
            claimed.push(range.index);
        }
        claimed.sort_unstable();
        assert_eq!(claimed, vec![0, 1, 2, 3, 4, 5]);
        assert!(cursor.claim().is_none());

        let claimer = ShardClaimer::new(ShardLayout::new(10, 3));
        assert_eq!(claimer.claim().unwrap().index, 0);
        claimer.reset(ShardLayout::new(5, 5));
        let only = claimer.claim().unwrap();
        assert_eq!((only.index, only.start, only.end), (0, 0, 5));
        assert!(claimer.claim().is_none());
    }

    #[test]
    fn shard_columns_preserve_ordinals_and_parts_validate() {
        let layout = ShardLayout::new(10, 4);
        let columns =
            ShardColumns::partition(layout, [(0, 3, "c"), (4, 1, "b"), (9, 0, "a")]).unwrap();
        assert_eq!(
            columns.into_ordered_entries(),
            vec![(0, "a"), (1, "b"), (3, "c")]
        );
        assert!(ShardColumns::<u8>::partition(ShardLayout::new(0, 1), []).is_err());

        let spec = ShardLayout::new(5, 2);
        let mut shards = ShardParts::new(spec);
        shards.insert((spec.range(1).unwrap(), "b")).unwrap();
        shards.insert((spec.range(0).unwrap(), "a")).unwrap();
        shards.insert((spec.range(2).unwrap(), "c")).unwrap();
        assert_eq!(shards.finish().unwrap(), vec!["a", "b", "c"]);

        let mut missing = ShardParts::new(spec);
        missing.insert((spec.range(0).unwrap(), "a")).unwrap();
        assert_eq!(
            missing.finish(),
            Err(ShardLayoutError::Missing { shard: 1 })
        );
    }

    #[test]
    fn range_slices_are_disjoint_and_cover_every_item() {
        let mut values: Vec<u32> = (0..11).collect();
        let layout = ShardLayout::new(values.len() as u32, 3);
        let mut ranges = RangeSlice::split(&mut values, layout);
        assert_eq!(ranges.len(), 4);
        for range in &mut ranges {
            for value in range.as_mut_slice() {
                *value += 1;
            }
        }
        assert_eq!(values, (1..=11).collect::<Vec<_>>());
    }
}
