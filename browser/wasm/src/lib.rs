//! Browser actor runtime on a single-threaded Tokio scheduler.
#![allow(dead_code)]
#![deny(unsafe_op_in_unsafe_fn)]
// NOTE: rustc treats exported symbol names as unsafe attributes. The only ABI
// is integers by value, with no raw pointers or memory ownership transfers.
mod clock;
mod duplex;
mod mail;
mod mesh;
mod routing;
mod wire;

#[unsafe(no_mangle)]
pub extern "C" fn monarch_abi() -> i32 {
    1
}
