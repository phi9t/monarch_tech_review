//! Synchronous scalar ABI for Monarch's ndslice geometry.
//!
//! The browser worker calls reset, axis once per dimension, then dense
//! (logical extent) or build (physical slice). Read all results before
//! returning to the event loop. No pointers into Wasm memory cross the ABI.
//! All exports return -1 on error and nonnegative signed i32 on success.

use std::cell::RefCell;

#[allow(dead_code)]
mod ndslice {
    include!(concat!(env!("OUT_DIR"), "/generated_mesh.rs"));
}

use ndslice::Extent;
pub use ndslice::Slice;

#[derive(Default)]
struct Mesh {
    offset: usize,
    sizes: Vec<usize>,
    strides: Vec<usize>,
    coords: Vec<usize>,
    slice: Option<Slice>,
    dense: Option<Extent>,
}

impl Mesh {
    fn install(&mut self, slice: Slice) -> Option<usize> {
        // Rust uses usize. Every index returned over our scalar ABI must
        // also fit a JS-visible signed i32, including the last physical rank.
        let len = slice.len();
        i32::try_from(len).ok()?;
        i32::try_from(slice.offset()).ok()?;
        if len > 0 {
            i32::try_from(slice.get(len - 1).ok()?).ok()?;
        }
        if slice.strides().iter().any(|&n| n > i32::MAX as usize) {
            return None;
        }
        self.slice = Some(slice);
        self.dense = None;
        Some(len)
    }
}

thread_local! {
    static MESH: RefCell<Mesh> = RefCell::default();
}

fn with_mesh(f: impl FnOnce(&mut Mesh) -> Option<usize>) -> i32 {
    MESH.with_borrow_mut(f)
        .and_then(|n| i32::try_from(n).ok())
        .unwrap_or(-1)
}

fn read(f: impl FnOnce(&Slice) -> Option<usize>) -> i32 {
    with_mesh(|m| f(m.slice.as_ref()?))
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_reset(offset: i32) -> i32 {
    with_mesh(|m| {
        *m = Mesh::default();
        m.offset = offset.try_into().ok()?;
        Some(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_axis(size: i32, stride: i32, coord: i32) -> i32 {
    with_mesh(|m| {
        if m.slice.is_some() || size < 0 || stride < 0 || coord < 0 {
            return None;
        }
        m.sizes.push(size as usize);
        m.strides.push(stride as usize);
        m.coords.push(coord as usize);
        Some(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_dense() -> i32 {
    with_mesh(|m| {
        // new_row_major walks backwards and len walks forwards. A zero-sized
        // axis can mask overflow in one direction but not in the other.
        m.sizes
            .iter()
            .rev()
            .try_fold(1usize, |n, &s| n.checked_mul(s))?;
        m.sizes.iter().try_fold(1usize, |n, &s| n.checked_mul(s))?;
        // Axis names stay in Python. Extent uses ordinal positions here.
        let extent = Extent::new(vec![String::new(); m.sizes.len()], m.sizes.clone()).ok()?;
        let len = m.install(extent.to_slice())?;
        m.dense = Some(extent);
        Some(len)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_build() -> i32 {
    with_mesh(|m| {
        let slice = Slice::new(m.offset, m.sizes.clone(), m.strides.clone()).ok()?;
        m.install(slice)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_len() -> i32 {
    read(|s| Some(s.len()))
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_offset() -> i32 {
    read(|s| Some(s.offset()))
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_size(axis: i32) -> i32 {
    read(|s| s.sizes().get(axis as usize).copied())
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_stride(axis: i32) -> i32 {
    read(|s| s.strides().get(axis as usize).copied())
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_get(index: i32) -> i32 {
    read(|s| {
        // The upstream get() divides by each size before checking bounds.
        if s.is_empty() {
            return None;
        }
        s.get(index.try_into().ok()?).ok()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_index(rank: i32) -> i32 {
    read(|s| s.index(rank.try_into().ok()?).ok())
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_location() -> i32 {
    with_mesh(|m| {
        if let Some(extent) = &m.dense {
            return extent.rank_of_coords(&m.coords).ok();
        }
        let slice = m.slice.as_ref()?;
        // Slice::location checks dimensionality and arithmetic, but callers
        // are responsible for bounds for individual coordinates.
        if m.coords.iter().zip(slice.sizes()).any(|(i, n)| i >= n) {
            return None;
        }
        slice.location(&m.coords).ok()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_coordinates(rank: i32) -> i32 {
    with_mesh(|m| {
        m.coords.clear();
        let rank = rank.try_into().ok()?;
        m.coords = match &m.dense {
            Some(extent) => extent.point_of_rank(rank).ok()?.coords(),
            None => m.slice.as_ref()?.coordinates(rank).ok()?,
        };
        Some(m.coords.len())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_coord(axis: i32) -> i32 {
    with_mesh(|m| m.coords.get(axis as usize).copied())
}

fn select(f: impl FnOnce(&Slice) -> Option<Slice>) -> i32 {
    with_mesh(|m| {
        let next = f(m.slice.as_ref()?)?;
        let len = m.install(next)?;
        m.coords.clear();
        Some(len)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_at(axis: i32, index: i32) -> i32 {
    select(|s| s.at(axis.try_into().ok()?, index.try_into().ok()?).ok())
}

#[unsafe(no_mangle)]
pub extern "C" fn mesh_select(axis: i32, begin: i32, end: i32, step: i32) -> i32 {
    select(|s| {
        // The Python caller normalizes indices with slice.indices(size).
        let axis = axis.try_into().ok()?;
        if step <= 0 || end as usize > *s.sizes().get(axis)? {
            return None;
        }
        s.select(axis, begin.try_into().ok()?, end as usize, step as usize)
            .ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_rank_and_physical_slice_round_trip() {
        assert_eq!(mesh_reset(0), 0);
        for (size, coordinate) in [(3, 2), (1, 0), (4, 3)] {
            assert_eq!(mesh_axis(size, 0, coordinate), 0);
        }
        assert_eq!(mesh_dense(), 12);
        assert_eq!([mesh_stride(0), mesh_stride(1), mesh_stride(2)], [4, 4, 1]);
        assert_eq!(mesh_location(), 11);
        assert_eq!(mesh_coordinates(6), 3);
        assert_eq!([mesh_coord(0), mesh_coord(1), mesh_coord(2)], [1, 0, 2]);
        assert_eq!(mesh_select(2, 1, 4, 2), 6);
        assert_eq!(mesh_at(1, 0), 6);
        assert_eq!([mesh_offset(), mesh_size(1), mesh_stride(1)], [1, 2, 2]);
        for (index, rank) in [1, 3, 5, 7, 9, 11].into_iter().enumerate() {
            assert_eq!(mesh_get(index as i32), rank);
            assert_eq!(mesh_index(rank), index as i32);
            assert_eq!(mesh_coordinates(rank), 2);
            assert_eq!(mesh_location(), rank);
        }
        assert_eq!(mesh_coordinates(2), -1);
        assert_eq!(mesh_coord(0), -1);
        assert_eq!(mesh_index(2), -1);
        assert_eq!(mesh_get(6), -1);
    }

    #[test]
    fn physical_slice_transpose_and_scalar() {
        mesh_reset(5);
        mesh_axis(3, 1, 1);
        mesh_axis(2, 6, 1);
        assert_eq!(mesh_build(), 6);
        assert_eq!(mesh_location(), 12);
        assert_eq!(mesh_get(1), 11);
        assert_eq!(mesh_at(0, 1), 2);
        assert_eq!(mesh_at(0, 1), 1);
        assert_eq!(mesh_size(0), -1);
        assert_eq!(mesh_get(0), 12);
        assert_eq!(mesh_coordinates(12), 0);
        assert_eq!(mesh_location(), 12);
    }

    #[test]
    fn errors_cross_the_abi_without_panics() {
        mesh_reset(0);
        assert_eq!(mesh_axis(2, -1, 0), -1);
        mesh_axis(2, 1, 0);
        mesh_axis(2, 1, 0);
        assert_eq!(mesh_build(), -1); // overlapping axes
        assert_eq!(mesh_len(), -1);
        mesh_reset(0);
        mesh_axis(0, 0, 0);
        assert_eq!(mesh_build(), 0);
        assert_eq!(mesh_get(0), -1);
        assert_eq!(mesh_coordinates(0), -1);
        mesh_reset(0);
        mesh_axis(i32::MAX, 0, 0);
        mesh_axis(2, 0, 0);
        assert_eq!(mesh_dense(), -1); // count would not fit the ABI
        mesh_reset(0);
        mesh_axis(4, 1, 4);
        assert_eq!(mesh_build(), 4);
        assert_eq!(mesh_location(), -1);
        assert_eq!(mesh_select(0, 0, 4, 0), -1);
        assert_eq!(mesh_select(0, 3, 3, 1), -1);
        assert_eq!(mesh_at(0, 4), -1);
        assert_eq!(mesh_len(), 4); // rejected transformations leave the input intact
    }
}
