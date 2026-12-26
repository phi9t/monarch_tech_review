//! Pure, synchronous entry points for Monarch channel lessons.
//! The generated snippets retain the v0.8.1 header writers, sequence decisions,
//! and AckWatermark::record. No sockets, clocks, Tokio tasks, or host callbacks.
use std::collections::BTreeSet;

// Only the parts of the native types used by the extracted methods.
struct Next {
    seq: u64,
}

enum Frame<M> {
    Message(u64, M),
}

enum RecvLoopError {
    UnknownSession(String),
    SequenceError(String),
}

#[derive(Default)]
struct AckWatermark {
    received: BTreeSet<u64>,
    highest_contiguous: Option<u64>,
    msgs_since_report: u64,
}

include!(concat!(env!("OUT_DIR"), "/generated_wire.rs"));

fn combine(hi: u32, lo: u32) -> u64 {
    (u64::from(hi) << 32) | u64::from(lo)
}

fn byte(header: &[u8], index: u32) -> i32 {
    header.get(index as usize).copied().map_or(-1, i32::from)
}

/// Return byte 0..12 of the 13-byte LinkInit, or -1 for invalid inputs.
/// Select simplex with 0 and duplex with 1. Split the session ID into two u32 words.
#[unsafe(no_mangle)]
pub extern "C" fn wire_link_byte(kind: u32, hi: u32, lo: u32, stream: u32, index: u32) -> i32 {
    let kind = match kind {
        0 => ProtocolKind::Simplex,
        1 => ProtocolKind::Duplex,
        _ => return -1,
    };
    let Ok(stream) = u8::try_from(stream) else {
        return -1;
    };
    let header = link_header(kind, SessionId(combine(hi, lo)), stream);
    byte(&header, index)
}

/// The wire length has 56 bits. Keep all of them even on wasm32.
/// No body is allocated, and the transport's configured message cap is separate.
#[unsafe(no_mangle)]
pub extern "C" fn wire_frame_byte(tag: u32, hi: u32, lo: u32, index: u32) -> i32 {
    let Ok(tag) = u8::try_from(tag) else {
        return -1;
    };
    let len = combine(hi, lo);
    if len >= (1 << 56) {
        return -1;
    }
    byte(&frame_header(tag, len), index)
}

/// Evaluate one ordered, decoded frame assuming the local delivery queue accepts it.
/// 0 = delivered, 1 = duplicate, 2 = unknown session, 3 = sequence error.
#[unsafe(no_mangle)]
pub extern "C" fn wire_accept(expected: u32, seq: u32) -> i32 {
    match receive(expected.into(), seq.into()) {
        Ok(next) => i32::from(next == u64::from(expected)),
        Err(RecvLoopError::UnknownSession(_reason)) => 2,
        Err(RecvLoopError::SequenceError(_reason)) => 3,
    }
}

/// Replay up to eight sequence numbers, each 0..15, low nibble first.
/// Return the largest contiguous value starting at 0, -1 for no prefix, -2 for bad count.
#[unsafe(no_mangle)]
pub extern "C" fn wire_watermark(samples: u32, count: u32) -> i32 {
    if count > 8 {
        return -2;
    }
    let mut state = AckWatermark::default();
    let mut watermark = None;
    for i in 0..count {
        watermark = state.record(u64::from((samples >> (4 * i)) & 15));
    }
    watermark.map_or(-1, |last| last as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preamble_contains_big_endian_session_and_stream() {
        for (kind, magic) in [(0, b"SMP\0"), (1, b"DPX\0")] {
            let encoded: Vec<_> = (0..13)
                .map(|i| wire_link_byte(kind, 0x01020304, 0x85060708, 255, i) as u8)
                .collect();
            assert_eq!(&encoded[..4], magic);
            assert_eq!(&encoded[4..], &[1, 2, 3, 4, 0x85, 6, 7, 8, 255]);
        }
        assert_eq!(wire_link_byte(0, 0, 0, 0, 13), -1);
        assert_eq!(wire_link_byte(2, 0, 0, 0, 0), -1);
        assert_eq!(wire_link_byte(0, 0, 0, 256, 0), -1);
    }

    #[test]
    fn framing_keeps_the_high_three_length_bytes() {
        let encoded: Vec<_> = (0..8)
            .map(|i| wire_frame_byte(1, 0x020304, 0x05060708, i))
            .collect();
        assert_eq!(encoded, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(wire_frame_byte(0, 0xffffff, u32::MAX, 7), 255);
        assert_eq!(wire_frame_byte(0, 1 << 24, 0, 0), -1);
        assert_eq!(wire_frame_byte(256, 0, 0, 0), -1);
        assert_eq!(wire_frame_byte(0, 0, 0, 8), -1);
    }

    #[test]
    fn ordered_frames_distinguish_duplicates_and_gaps() {
        assert_eq!(wire_accept(u32::MAX, u32::MAX), 0);
        assert_eq!(wire_accept(2, 1), 1);
        assert_eq!(wire_accept(0, 2), 2);
        assert_eq!(wire_accept(2, 3), 3);
    }

    #[test]
    fn out_of_order_ack_waits_for_gaps_and_ignores_duplicates() {
        // Arrival order 2, 0, 2, 1, 4, 3.
        let observed: Vec<_> = (0..=6).map(|n| wire_watermark(0x341202, n)).collect();
        assert_eq!(observed, [-1, -1, 0, 0, 2, 2, 4]);
        assert_eq!(wire_watermark(0xfedcba98, 8), -1);
        assert_eq!(wire_watermark(0, 9), -2);
    }
}
