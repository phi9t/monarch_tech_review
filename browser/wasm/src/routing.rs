//! Dense 2D view adapter for Monarch's cast geometry. The generated Rust
//! selects communication children. This module records their parent ranks.
//! There are no CastActors, messages or transport in this geometry query.

use crate::mesh::Slice;
use std::cell::RefCell;

include!(concat!(env!("OUT_DIR"), "/generated_routing.rs"));

const ROOT: i32 = -1;
const INVALID: i32 = -2;
const MAX_RANKS: i32 = 4096;

thread_local! {
    static PARENTS: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

fn parents(rows: i32, cols: i32, policy: i32, fanout: i32) -> Option<Vec<i32>> {
    let count = rows.checked_mul(cols)?;
    if rows <= 0 || cols <= 0 || count > MAX_RANKS {
        return None;
    }
    let tiling = match policy {
        0 => TilingPolicy::BoundedFanout {
            fanout: NonZeroUsize::new(usize::try_from(fanout).ok()?)?,
        },
        1 => TilingPolicy::BlockPartitioning,
        2 => TilingPolicy::Bisection,
        _ => return None,
    };

    let root = Tile::from_space(Slice::new_row_major(vec![rows as usize, cols as usize]));
    let mut result = vec![INVALID; count as usize];
    result[root.root_rank()] = ROOT;
    // A one-dimensional fanout-one route can be as deep as the mesh.
    // Keep the traversal on the heap even when the WebAssembly stack is small.
    let mut pending = vec![root];
    while let Some(tile) = pending.pop() {
        for child in tiling.children(&tile) {
            let slot = result.get_mut(child.root_rank())?;
            if *slot != INVALID {
                return None;
            }
            *slot = tile.root_rank() as i32;
            pending.push(child);
        }
    }
    (!result.contains(&INVALID)).then_some(result)
}

/// Select bounded fanout (0), block partitioning (1) or bisection (2).
/// Return the rank count or -2 on invalid input, clearing the previous plan.
#[unsafe(no_mangle)]
pub extern "C" fn cast_plan(rows: i32, cols: i32, policy: i32, fanout: i32) -> i32 {
    let plan = parents(rows, cols, policy, fanout);
    let status = plan.as_ref().map_or(INVALID, |p| p.len() as i32);
    PARENTS.with(|state| *state.borrow_mut() = plan.unwrap_or_default());
    status
}

/// Return a row-major parent rank, -1 for the root or -2 outside the plan.
#[unsafe(no_mangle)]
pub extern "C" fn cast_parent(rank: i32) -> i32 {
    PARENTS.with(|state| {
        state
            .borrow()
            .get(rank as usize)
            .copied()
            .unwrap_or(INVALID)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contracted_anchors_and_left_heavy_intervals() {
        assert_eq!(parents(2, 2, 1, 0).unwrap(), [-1, 0, 0, 2]);
        assert_eq!(parents(1, 8, 0, 2).unwrap(), [-1, 0, 1, 2, 1, 0, 5, 5]);
        assert_eq!(parents(1, 5, 2, 0).unwrap(), [-1, 0, 0, 2, 3]);
        // Two active dimensions force two root children despite the cap.
        assert_eq!(parents(2, 2, 0, 1).unwrap(), [-1, 0, 0, 2]);
    }

    #[test]
    fn invalid_plans_do_not_leak_previous_routes() {
        assert_eq!(cast_plan(1, MAX_RANKS, 0, 1), MAX_RANKS);
        assert_eq!(cast_parent(MAX_RANKS - 1), MAX_RANKS - 2);
        assert_eq!(cast_parent(-1), INVALID);
        assert_eq!(cast_parent(MAX_RANKS), INVALID);
        for args in [
            (1, 2, 0, 0),
            (0, 1, 1, 1),
            (1, 1, 3, 1),
            (1, MAX_RANKS + 1, 1, 1),
            (i32::MAX, i32::MAX, 2, 1),
        ] {
            assert_eq!(cast_plan(args.0, args.1, args.2, args.3), INVALID);
            assert_eq!(cast_parent(0), INVALID);
        }
    }
}
