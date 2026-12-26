//! Hyperactor port identities for the browser's worker transport.
use std::cell::RefCell;
use std::fmt;

include!(concat!(env!("OUT_DIR"), "/generated_identity.rs"));

use id::{ActorId, Label, PortId, ProcId, Uid};
use port::Port;

// Replace the thiserror derive used when the upstream parser diagnoses a bad label.
impl fmt::Display for id::LabelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("label must not be empty"),
            Self::TooLong => f.write_str("label exceeds 63 characters"),
            Self::InvalidStart => f.write_str("label must start with a lowercase letter"),
            Self::InvalidEnd => f.write_str("label must end with a lowercase letter or digit"),
            Self::InvalidChar(ch) => write!(f, "label contains invalid character '{ch}'"),
        }
    }
}

// Replacing a worker changes the process uid even if its rank is reused.
// The two u32 words arrive separately to avoid rounding a u64 in JavaScript.
fn destination(proc: u32, actor: u32, generation: u32, port: u32) -> PortId {
    let proc_uid = (u64::from(generation) << 32) | u64::from(proc);
    let process = ProcId::new(
        Uid::instance_from_value(proc_uid, None),
        Some(Label::new("worker").unwrap()),
    );
    let actor = ActorId::new(
        Uid::instance_from_value(actor.into(), None),
        process,
        Some(Label::new("actor").unwrap()),
    );
    PortId::new(actor, Port::ephemeral(port.into()))
}

const CAPACITY: usize = 128;
thread_local! {
    static ADDRESS: RefCell<[u8; CAPACITY]> = const { RefCell::new([0; CAPACITY]) };
}

/// Offset of this Wasm instance's 128-byte scratch buffer. Copy the UTF-8
/// bytes synchronously between calls. No caller-supplied pointers are accepted.
#[unsafe(no_mangle)]
pub extern "C" fn port_buffer() -> usize {
    ADDRESS.with(|buf| buf.as_ptr() as usize)
}

/// Format the destination into the scratch buffer and return the byte count.
#[unsafe(no_mangle)]
pub extern "C" fn port_format(proc: u32, actor: u32, generation: u32, port: u32) -> usize {
    let text = destination(proc, actor, generation, port).to_string();
    ADDRESS.with_borrow_mut(|buf| buf[..text.len()].copy_from_slice(text.as_bytes()));
    text.len()
}

/// Parse the bytes supplied by the transport. Compare identities using Hyperactor
/// equality, so display labels never determine the address of an instance.
#[unsafe(no_mangle)]
pub extern "C" fn port_matches(
    proc: u32,
    actor: u32,
    generation: u32,
    port: u32,
    len: usize,
) -> i32 {
    let received = ADDRESS.with_borrow(|buf| {
        let text = std::str::from_utf8(buf.get(..len)?).ok()?;
        parse::id::parse_port_id(text).ok()
    });
    i32::from(received.is_some_and(|id| id == destination(proc, actor, generation, port)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_component_is_part_of_the_address() {
        let len = port_format(1, 2, 3, 4);
        assert_eq!(port_matches(1, 2, 3, 4, len), 1);
        assert_eq!(port_matches(0, 2, 3, 4, len), 0);
        assert_eq!(port_matches(1, 0, 3, 4, len), 0);
        assert_eq!(port_matches(1, 2, 0, 4, len), 0);
        assert_eq!(port_matches(1, 2, 3, 0, len), 0);
        let max = u32::MAX;
        let len = port_format(max, max, max, max);
        assert_eq!(port_matches(max, max, max, max, len), 1);
        assert_eq!(port_matches(max - 1, max, max, max, len), 0);
    }

    #[test]
    fn label_changes_are_metadata_but_port_variants_are_distinct() {
        let len = port_format(1, 2, 0, 4);
        ADDRESS.with_borrow(|buf| assert_eq!(&buf[..len], b"actor<3>.worker<2>:4"));
        for (input, result) in [
            ("trainer<3>.other<2>:4", 1),
            ("<3>.<2>:4", 1),
            ("actor.worker:4", 0),
            ("<3>.<2>:<5>", 0),
            ("<3>.<2>!signal", 0),
            ("<3>.<2>:4junk", 0),
            ("<3>.<0>:4", 0),
            ("<3>.<2>:18446744073709551616", 0),
            ("<3>.<zzzzzzzzzzzz>:4", 0),
        ] {
            ADDRESS.with_borrow_mut(|buf| buf[..input.len()].copy_from_slice(input.as_bytes()));
            assert_eq!(port_matches(1, 2, 0, 4, input.len()), result, "{input}");
        }
    }

    #[test]
    fn malformed_buffers_fail_closed() {
        ADDRESS.with_borrow_mut(|buf| buf.fill(0xff));
        for len in [0, 1, CAPACITY, CAPACITY + 1, usize::MAX] {
            assert_eq!(port_matches(0, 0, 0, 0, len), 0);
        }
    }
}
