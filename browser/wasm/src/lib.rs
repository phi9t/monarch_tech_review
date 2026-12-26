//! Browser actor runtime on a single-threaded Tokio scheduler.
#![allow(dead_code)]
#![deny(unsafe_op_in_unsafe_fn)]
// rustc treats exported symbol names as unsafe attributes. The ABI accepts
// scalar inputs and returns offsets into instance-owned packet and port buffers.
// The host copies the bytes before the next modifying call.
mod clock;
mod duplex;
mod health;
mod identity;
mod mail;
mod mesh;
mod packet;
mod routing;
mod wire;

#[unsafe(no_mangle)]
pub extern "C" fn monarch_abi() -> i32 {
    1
}
