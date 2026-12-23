//! Stage-level parallel planning.

use crate::shard::ShardLayout;

/// Access pattern promised by a stage to the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageAccess {
    /// Read-only work; any number of shards may overlap.
    ReadOnly,
    /// Each shard writes a disjoint range owned by that shard.
    DisjointWrite,
    /// Each shard produces a delta installed by a single commit sink.
    StagedWrite,
    /// Must run on one task; no shard expansion.
    Serial,
}

/// Coarse cost class for a single item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemCost {
    Tiny,
    Small,
    Medium,
    Large,
}

/// Workload description for a stage prior to execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageLoad {
    pub items: u32,
    pub state_shard_len: u32,
    pub cost: ItemCost,
    pub min_items_per_shard: u32,
}

impl StageLoad {
    #[inline]
    pub fn new(items: u32, state_shard_len: u32, cost: ItemCost) -> Self {
        Self {
            items,
            state_shard_len: state_shard_len.max(1),
            cost,
            min_items_per_shard: 1,
        }
    }

    #[inline]
    pub fn with_min_items_per_shard(mut self, min_items: u32) -> Self {
        self.min_items_per_shard = min_items.max(1);
        self
    }
}

/// Upper bound and serial threshold policy for a compiled task group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagePolicy {
    pub max_tasks: usize,
    pub serial_below_items_per_worker: u32,
    pub access: StageAccess,
}

impl StagePolicy {
    #[inline]
    pub fn new(max_tasks: usize) -> Self {
        Self {
            max_tasks: max_tasks.max(1),
            serial_below_items_per_worker: 1,
            access: StageAccess::ReadOnly,
        }
    }

    #[inline]
    pub fn with_serial_threshold(mut self, items_per_worker: u32) -> Self {
        self.serial_below_items_per_worker = items_per_worker.max(1);
        self
    }

    #[inline]
    pub fn with_access(mut self, access: StageAccess) -> Self {
        self.access = access;
        self
    }
}

impl Default for StagePolicy {
    #[inline]
    fn default() -> Self {
        Self::new(1)
    }
}

/// Concrete parallel plan for a single run of a stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParallelPlan {
    pub layout: ShardLayout,
    pub active_tasks: usize,
    pub slot_cap: usize,
    pub serial: bool,
}

impl ParallelPlan {
    /// Derive a plan from `load`, runtime `workers`, and `policy`.
    #[inline]
    pub fn for_load(load: StageLoad, workers: usize, policy: StagePolicy) -> Self {
        let slot_cap = policy.max_tasks.max(1);
        if load.items == 0 {
            return Self {
                layout: ShardLayout::new(0, 1),
                active_tasks: 0,
                slot_cap,
                serial: true,
            };
        }
        if policy.access == StageAccess::Serial {
            return Self {
                layout: ShardLayout::new(load.items, load.items),
                active_tasks: 1,
                slot_cap,
                serial: true,
            };
        }

        let workers = workers.max(1);
        let serial_threshold =
            (workers as u64).saturating_mul(u64::from(policy.serial_below_items_per_worker.max(1)));
        let cost_is_tiny = load.cost == ItemCost::Tiny;
        let too_small_for_parallel = u64::from(load.items) < serial_threshold
            || (cost_is_tiny
                && workers > 1
                && u64::from(load.items) < (workers as u64).saturating_mul(16));
        if too_small_for_parallel {
            return Self {
                layout: ShardLayout::new(load.items, load.items),
                active_tasks: 1,
                slot_cap,
                serial: true,
            };
        }

        let desired_tasks = workers
            .min(slot_cap)
            .min(usize::try_from(load.items).unwrap_or(usize::MAX))
            .max(1);
        let desired_tasks = u32::try_from(desired_tasks).unwrap_or(u32::MAX);
        let minimum = u64::from(load.min_items_per_shard.max(1));
        let state_len = u64::from(load.state_shard_len.max(1));
        let items = u64::from(load.items);
        let raw_len = items.div_ceil(u64::from(desired_tasks)).max(1);
        let state_aligned = raw_len.div_ceil(state_len).max(1).saturating_mul(state_len);
        let shard_len = state_aligned.max(minimum);
        let shard_len = u32::try_from(shard_len.min(items))
            .unwrap_or(u32::MAX)
            .max(1);
        let layout = ShardLayout::new(load.items, shard_len);
        let active_tasks = layout.shard_count() as usize;
        let serial = active_tasks <= 1;
        Self {
            layout,
            active_tasks,
            slot_cap,
            serial,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_load_keeps_all_slots_skipped() {
        let plan = ParallelPlan::for_load(
            StageLoad::new(0, 1, ItemCost::Large),
            8,
            StagePolicy::new(8),
        );
        assert_eq!(plan.active_tasks, 0);
        assert_eq!(plan.slot_cap, 8);
        assert!(plan.serial);
    }

    #[test]
    fn tiny_load_stays_serial_until_threshold() {
        let plan = ParallelPlan::for_load(
            StageLoad::new(100, 1, ItemCost::Tiny),
            8,
            StagePolicy::new(8),
        );
        assert!(plan.serial);
        assert_eq!(plan.active_tasks, 1);

        let plan = ParallelPlan::for_load(
            StageLoad::new(100_000, 1, ItemCost::Large),
            8,
            StagePolicy::new(8),
        );
        assert!(!plan.serial);
        assert_eq!(plan.active_tasks, 8);
    }

    #[test]
    fn slot_cap_and_state_alignment_are_honored() {
        let plan = ParallelPlan::for_load(
            StageLoad::new(10_000, 1, ItemCost::Medium).with_min_items_per_shard(1_000),
            32,
            StagePolicy::new(4),
        );
        assert_eq!(plan.active_tasks, 4);
        assert!(plan.layout.shard_len() >= 1_000);

        let aligned = ParallelPlan::for_load(
            StageLoad::new(10_000, 1_024, ItemCost::Medium),
            8,
            StagePolicy::new(8),
        );
        assert_eq!(aligned.layout.shard_len(), 2_048);
        assert_eq!(aligned.layout.shard_count(), 5);
    }

    #[test]
    fn serial_access_and_threshold_override_large_work() {
        let policy = StagePolicy::new(8).with_access(StageAccess::Serial);
        let plan = ParallelPlan::for_load(StageLoad::new(1_000_000, 1, ItemCost::Large), 8, policy);
        assert!(plan.serial);
        assert_eq!(plan.active_tasks, 1);

        let plan = ParallelPlan::for_load(
            StageLoad::new(1_000_000, 1, ItemCost::Large),
            8,
            StagePolicy::new(8).with_serial_threshold(200_000),
        );
        assert!(plan.serial);
        assert_eq!(plan.active_tasks, 1);
    }
}
