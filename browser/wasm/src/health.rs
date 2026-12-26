//! The controller owns one health table per worker pool. Assign each worker
//! a fresh rank for its lifetime, even if it replaces a failed worker.
//! Monotonic generations order reports. A rank's first terminating report
//! (including Stopping) is final, as in Hyperactor's mesh controller.

use std::cell::RefCell;
use std::time::Duration;

// The controller only needs identity for its rank map. Mesh slicing and
// coordinate conversion happen before the browser addresses a worker.
type Point = i32;
include!(concat!(env!("OUT_DIR"), "/generated_health.rs"));

use resource::Status;

thread_local! {
    static HEALTH: RefCell<HealthState> = RefCell::default();
}

#[unsafe(no_mangle)]
pub extern "C" fn health_reset() {
    HEALTH.with_borrow_mut(|health| health.statuses.clear());
}

/// 1 for a new or changed status, 0 for an unchanged or rejected report,
/// -1 for an invalid argument. Errors and elapsed times stay in the host.
#[unsafe(no_mangle)]
pub extern "C" fn health_update(rank: i32, status: i32, generation: i32) -> i32 {
    if rank < 0 || generation < 0 {
        return -1;
    }
    let status = match status {
        1 => Status::Initializing,
        2 => Status::Running,
        3 => Status::Stopping,
        4 => Status::Stopped,
        5 => Status::Failed(String::new()),
        6 => Status::Timeout(Duration::ZERO),
        _ => return -1,
    };
    HEALTH.with_borrow_mut(|health| i32::from(health.maybe_update(rank, status, generation as u64)))
}

#[unsafe(no_mangle)]
pub extern "C" fn health_status(rank: i32) -> i32 {
    if rank < 0 {
        return -1;
    }
    HEALTH.with_borrow(|health| match health.statuses.get(&rank).map(|(s, _)| s) {
        None | Some(Status::NotExist) => 0,
        Some(Status::Initializing) => 1,
        Some(Status::Running) => 2,
        Some(Status::Stopping) => 3,
        Some(Status::Stopped) => 4,
        Some(Status::Failed(_)) => 5,
        Some(Status::Timeout(_)) => 6,
        Some(Status::Unknown) => -1,
    })
}

/// 0 for no terminating workers (including an empty pool), 1 for some, 2 for all.
#[unsafe(no_mangle)]
pub extern "C" fn health_terminating() -> i32 {
    HEALTH.with_borrow(|health| {
        if !health.any_terminating() {
            0
        } else if health.all_terminating() {
            2
        } else {
            1
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unchanged_reports_advance_generation_and_ties_are_accepted() {
        health_reset();
        assert_eq!(health_update(0, 1, 1), 1);
        assert_eq!(health_update(0, 1, 3), 0);
        assert_eq!(health_update(0, 5, 2), 0);
        assert_eq!(health_status(0), 1);
        assert_eq!(health_update(0, 2, 3), 1);
        assert_eq!(health_status(0), 2);
    }

    #[test]
    fn first_terminating_report_wins_until_a_fresh_pool() {
        for status in 3..=6 {
            health_reset();
            assert_eq!(health_status(1), 0);
            assert_eq!(health_terminating(), 0);
            assert_eq!(health_update(0, 1, 1), 1);
            assert_eq!(health_update(1, 1, 1), 1);
            assert_eq!(health_update(1, status, 2), 1);
            assert_eq!(health_terminating(), 1);
            assert_eq!(health_update(1, 2, 3), 0);
            assert_eq!(health_update(1, 4, 4), 0);
            assert_eq!(health_status(1), status);
            assert_eq!(health_update(0, 4, 2), 1);
            assert_eq!(health_terminating(), 2);
        }
    }

    #[test]
    fn invalid_reports_never_insert_workers() {
        health_reset();
        assert_eq!(health_update(-1, 1, 1), -1);
        assert_eq!(health_update(0, 1, -1), -1);
        assert_eq!(health_update(0, 0, 1), -1);
        assert_eq!(health_update(0, 7, 1), -1);
        assert_eq!(health_status(-1), -1);
        assert_eq!(health_status(0), 0);
        assert_eq!(health_update(1, 5, 1), 1);
        assert_eq!(health_terminating(), 2);
    }
}
