use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use shardag_exec::compute::ComputeExecutor;

#[test]
fn concurrent_runs_complete_and_keep_shard_indices_unique() {
    let pool = Arc::new(ComputeExecutor::try_new(4).expect("compute pool"));
    let first = Arc::new([const { AtomicUsize::new(0) }; 4]);
    let second = Arc::new([const { AtomicUsize::new(0) }; 4]);

    let a = Arc::clone(&pool);
    let a_slots = Arc::clone(&first);
    let first_thread = thread::spawn(move || {
        a.run(4, |worker| {
            a_slots[worker].fetch_add(1, Ordering::Relaxed);
        });
    });
    let b = Arc::clone(&pool);
    let b_slots = Arc::clone(&second);
    let second_thread = thread::spawn(move || {
        b.run_secondary(4, |worker| {
            b_slots[worker].fetch_add(1, Ordering::Relaxed);
        });
    });

    first_thread.join().expect("first run");
    second_thread.join().expect("second run");
    for worker in 0..4 {
        assert_eq!(first[worker].load(Ordering::Relaxed), 1);
        assert_eq!(second[worker].load(Ordering::Relaxed), 1);
    }
}

#[test]
fn task_panic_reaches_caller_without_killing_pool() {
    let pool = ComputeExecutor::try_new(2).expect("compute pool");
    let failed = catch_unwind(AssertUnwindSafe(|| {
        pool.run(2, |worker| {
            if worker == 0 {
                panic!("intentional compute panic");
            }
        });
    }));
    assert!(failed.is_err());

    let seen = AtomicUsize::new(0);
    pool.run(2, |_| {
        seen.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(seen.load(Ordering::Relaxed), 2);
}
