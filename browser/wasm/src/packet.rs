//! One Hyperactor frame per MessagePort transfer. Each Worker has its own
//! Wasm instance. JS copies into a fresh reservation, synchronously encodes
//! or decodes it, then copies the result before the next mutating call.

use crate::duplex::Mux;
use crate::mail::drive;
use bytes::Bytes;
use std::cell::RefCell;

const HEADER: usize = 8;
const LIMIT: usize = 8 * 1024 * 1024;
const INVALID: i32 = -1;

async fn encode(body: &[u8], tag: u8) -> Option<Bytes> {
    let mut wire = Vec::new();
    {
        let mux = Mux::new(tokio::io::empty(), &mut wire, LIMIT);
        let stream = mux.stream(tag);
        if body.len() > stream.max_frame_len() {
            return None;
        }
        stream.write(body).drive().await.ok()?;
    }
    Some(wire.into())
}

async fn decode(wire: &[u8]) -> Option<(u8, Bytes)> {
    // Peek the tag to select a stream that can never wait for a different
    // MessagePort event. Bound allocation by the actual available bytes.
    let available = wire.len().checked_sub(HEADER)?;
    let tag = wire[0];
    let mux = Mux::new(wire, tokio::io::sink(), LIMIT.min(available));
    let body = mux.stream(tag).next().await.ok()??;
    // A trailing byte or a second frame is a protocol error.
    (body.len() == available).then_some((tag, body))
}

enum Buffer {
    Input(Vec<u8>),
    Output(u8, Bytes),
}

thread_local! {
    static SLOT: RefCell<Option<Buffer>> = const { RefCell::new(None) };
}

// Only expose offsets into allocations owned by this instance. No pointer
// supplied by the caller is ever dereferenced or freed.
fn publish(mut buffer: Buffer) -> i32 {
    let address = match &mut buffer {
        Buffer::Input(data) => data.as_mut_ptr() as usize,
        Buffer::Output(_, data) => data.as_ptr() as usize,
    };
    let Ok(offset) = i32::try_from(address) else {
        return INVALID;
    };
    SLOT.set(Some(buffer));
    offset
}

#[unsafe(no_mangle)]
pub extern "C" fn packet_reserve(len: i32) -> i32 {
    SLOT.set(None);
    if !(0..=(LIMIT + HEADER) as i32).contains(&len) {
        return INVALID;
    }
    publish(Buffer::Input(vec![0; len as usize]))
}

fn transform(operation: impl FnOnce(&[u8]) -> Option<(u8, Bytes)>) -> i32 {
    // Consume even on error. A stale input or output cannot be reused.
    let Some(Buffer::Input(data)) = SLOT.take() else {
        return INVALID;
    };
    let Some((tag, result)) = operation(&data) else {
        return INVALID;
    };
    publish(Buffer::Output(tag, result))
}

#[unsafe(no_mangle)]
pub extern "C" fn packet_encode(tag: i32) -> i32 {
    transform(|data| {
        let tag = u8::try_from(tag).ok()?;
        Some((tag, drive(encode(data, tag))?))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn packet_decode() -> i32 {
    transform(|data| drive(decode(data)))
}

#[unsafe(no_mangle)]
pub extern "C" fn packet_len() -> i32 {
    SLOT.with_borrow(|slot| match slot {
        Some(Buffer::Output(_, data)) => data.len() as i32,
        _ => INVALID,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn packet_tag() -> i32 {
    SLOT.with_borrow(|slot| match slot {
        Some(Buffer::Output(tag, _)) => i32::from(*tag),
        _ => INVALID,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_zero_binary_and_limit() {
        for (tag, len) in [(0, 0), (255, 257), (1, LIMIT)] {
            let body: Vec<_> = (0..len).map(|i| i as u8).collect();
            let wire = drive(encode(&body, tag)).unwrap();
            let mut header = (len as u64).to_be_bytes();
            header[0] = tag;
            assert_eq!(wire[..HEADER], header);
            assert_eq!(wire[HEADER..], body);
            assert_eq!(drive(decode(&wire)), Some((tag, body.into())));
        }
        assert!(drive(encode(&vec![0; LIMIT + 1], 0)).is_none());
    }

    #[test]
    fn reject_truncated_oversized_and_concatenated_frames() {
        let wire = drive(encode(b"test", 42)).unwrap();
        for end in 0..wire.len() {
            assert!(drive(decode(&wire[..end])).is_none());
        }
        for suffix in [&[0][..], &wire[..]] {
            assert!(drive(decode(&[wire.as_ref(), suffix].concat())).is_none());
        }
        for len in [LIMIT as u64 + 1, 1u64 << 32, (1u64 << 56) - 1] {
            assert!(drive(decode(&len.to_be_bytes())).is_none());
        }
    }

    #[test]
    fn error_consumes_input_and_invalidates_output() {
        for len in [-1, (LIMIT + HEADER + 1) as i32, i32::MAX] {
            assert_eq!(packet_reserve(len), INVALID);
        }
        for tag in [-1, 256] {
            SLOT.set(Some(Buffer::Input(vec![])));
            assert_eq!(packet_encode(tag), INVALID);
            assert_eq!(packet_encode(0), INVALID);
        }
        SLOT.set(Some(Buffer::Output(1, Bytes::from_static(b"old"))));
        assert_eq!((packet_tag(), packet_len()), (1, 3));
        assert_eq!(packet_decode(), INVALID);
        assert_eq!((packet_tag(), packet_len()), (INVALID, INVALID));
    }
}
