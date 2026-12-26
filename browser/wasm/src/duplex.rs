//! Hyperactor's asynchronous framing and tagged streams. The packet backend
//! and the bounded-pipe cancellation exercise share these state machines.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tokio::io::duplex;
use tokio::runtime::Builder;
use tokio::sync::OwnedMutexGuard;
use tokio::task::coop::unconstrained;

include!(concat!(env!("OUT_DIR"), "/generated_duplex.rs"));

const LIMIT: usize = 4096;
const BAD_ARGS: i32 = -1;
const TRUNCATED: i32 = -2;
const OVERSIZE: i32 = -3;
const FAILED: i32 = -4;

// Poll exactly once. Dropping a pending send/next future cancels the attempt.
// Both upstream objects must retain their partial progress for the next poll.
async fn attempt<F: Future>(future: F) -> Poll<F::Output> {
    let mut future = std::pin::pin!(future);
    poll_fn(|cx| Poll::Ready(future.as_mut().poll(cx))).await
}

async fn transfer(capacity: usize, len: usize, tag: u8, mode: i32) -> i32 {
    let (tx, rx) = duplex(capacity);
    let data = Bytes::from((0..len).map(|i| i as u8).collect::<Vec<_>>());
    let Ok(mut writer) = FrameWrite::new(tx, data.clone(), LIMIT, tag) else {
        return FAILED;
    };
    let mut reader = FrameReader::new(rx, if mode == 2 { len - 1 } else { LIMIT });

    // Each turn can consume at least one byte. This bound prevents waiting
    // indefinitely for host events, even if a future stops making progress.
    for turn in 1..=8 + len {
        let sent = match attempt(writer.send()).await {
            Poll::Ready(Ok(())) => true,
            Poll::Ready(Err(_)) => return FAILED,
            Poll::Pending => false,
        };
        let frame = match attempt(reader.next()).await {
            Poll::Pending if !sent && mode == 1 => {
                drop(writer);
                return match attempt(reader.next()).await {
                    Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::UnexpectedEof => TRUNCATED,
                    _ => FAILED,
                };
            }
            Poll::Pending if !sent => continue,
            Poll::Ready(Err(e)) if e.kind() == io::ErrorKind::InvalidData => return OVERSIZE,
            Poll::Ready(Ok(Some(frame))) if sent => frame,
            _ => return FAILED,
        };
        drop(writer.complete());
        if frame.0 == tag
            && frame.1 == data
            && matches!(attempt(reader.next()).await, Poll::Ready(Ok(None)))
        {
            return turn as i32;
        }
        return FAILED;
    }
    FAILED
}

/// Return the number of read/write turns after validating the tag, body and EOF.
/// Mode 0 resumes pending operations, 1 drops a blocked sender, 2 lowers the
/// receive limit below the body length. Errors are -1 invalid argument, -2
/// truncated frame, -3 oversized frame and -4 runtime or protocol failure.
#[unsafe(no_mangle)]
pub extern "C" fn duplex_transfer(capacity: i32, length: i32, tag: i32, mode: i32) -> i32 {
    if !(1..=LIMIT as i32).contains(&capacity)
        || !(0..=LIMIT as i32).contains(&length)
        || !(0..=255).contains(&tag)
        || !(0..=2).contains(&mode)
        || (length == 0 && mode == 2)
    {
        return BAD_ARGS;
    }
    let Ok(rt) = Builder::new_current_thread().build() else {
        return FAILED;
    };
    // Keep this bounded transfer independent of Tokio's cooperative task
    // budget so pending polls correspond to pipe pressure, even at one byte.
    rt.block_on(unconstrained(transfer(
        capacity as usize,
        length as usize,
        tag as u8,
        mode,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_tracks_all_header_and_body_boundaries() {
        for len in [0, 1, 17, 63, 257, 4096] {
            for capacity in 1..=32 {
                let turns = (len + 8 + capacity - 1) / capacity;
                assert_eq!(duplex_transfer(capacity, len, 255, 0), turns);
                assert_eq!(
                    duplex_transfer(capacity, len, 1, 1),
                    if turns > 1 { TRUNCATED } else { 1 }
                );
                if len > 0 {
                    assert_eq!(duplex_transfer(capacity, len, 0, 2), OVERSIZE);
                }
            }
        }
    }

    #[test]
    fn tagged_streams_resume_after_partial_writes_and_wrong_tag_reads() {
        crate::mail::drive(async {
            let (rx, tx) = duplex(1);
            let mux = Mux::new(rx, tx, LIMIT);
            let a = mux.stream(1);
            let b = mux.stream(2);
            let mut first = a.write(&b"one"[..]);
            let mut second = b.write(&b"two"[..]);

            // The first writer keeps its lock across cancellations. The
            // wrong reader can progress but must buffer the completed frame.
            for byte in 1..=11 {
                let written = attempt(first.drive()).await;
                assert_eq!(matches!(written, Poll::Ready(Ok(()))), byte == 11);
                assert!(attempt(second.drive()).await.is_pending());
                assert!(attempt(b.next()).await.is_pending());
            }
            let Poll::Ready(Ok(Some(body))) = attempt(a.next()).await else {
                panic!("missing buffered frame");
            };
            assert_eq!(body, b"one".as_slice());

            for byte in 1..=11 {
                let written = attempt(second.drive()).await;
                assert_eq!(matches!(written, Poll::Ready(Ok(()))), byte == 11);
                let read = attempt(b.next()).await;
                if byte < 11 {
                    assert!(read.is_pending());
                } else {
                    assert!(
                        matches!(read, Poll::Ready(Ok(Some(data))) if data == b"two".as_slice())
                    );
                }
            }
        });
    }

    #[test]
    fn rejects_unbounded_or_inconsistent_requests() {
        for (cap, len, tag, mode) in [
            (0, 1, 0, 0),
            (4097, 1, 0, 0),
            (3, 4097, 0, 0),
            (1, 0, 1, 2),
            (1, 1, 256, 0),
            (1, 1, 0, 3),
        ] {
            assert_eq!(duplex_transfer(cap, len, tag, mode), BAD_ARGS);
        }
    }
}
