//! Browser-specific addresses and work queue around upstream Hyperactor sequencing.
//! Integers identify logical destinations and Python-owned payloads. No Python
//! objects, raw pointers or OS resources cross the WebAssembly ABI.
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};

mod sender {
    use std::collections::HashMap as FxHashMap;
    use std::sync::{Arc, Mutex};
    type Uuid = u32;
    type ActorAddr = u32;

    // The local transport sends endpoint messages only. Explicit reply channels
    // use their own Python queues and do not consume handler sequence numbers.
    #[derive(Clone, Debug, Eq, PartialEq, Hash)]
    pub struct PortAddr(pub ActorAddr);
    impl PortAddr {
        fn actor_addr(&self) -> ActorAddr {
            self.0
        }
        fn port(&self) -> &Self {
            self
        }
        fn is_handler_port(&self) -> bool {
            true
        }
        fn is_control(&self) -> bool {
            false
        }
        fn is_ephemeral(&self) -> bool {
            false
        }
    }
    include!(concat!(env!("OUT_DIR"), "/generated_sender.rs"));
}
mod receiver {
    use super::sender::SeqInfo;
    type Uuid = u32;
    type ActorAddr = u32;

    // Hyperactor's warning sites are diagnostics only. Count rejected
    // duplicates without linking the native tracing subscriber.
    mod tracing {
        macro_rules! warn_drop {
            ($($item:tt)*) => {
                crate::mail::receiver::count_drop()
            };
        }
        pub(crate) use warn_drop as warn;
    }
    fn count_drop() {
        super::DROPS.with(|n| n.set(n.get() + 1))
    }
    include!(concat!(env!("OUT_DIR"), "/generated_receiver.rs"));

    use super::drive;
    use std::cell::Cell;
    use tokio::sync::oneshot;
    use tokio::task::JoinHandle;

    // A Direct envelope acknowledges a submission even if the handler ID
    // itself is still behind a sequence gap. Only Rust can enqueue this
    // marker. No JS timer, network operation or Python handler is awaited.
    enum Command {
        Ticket(u32),
        Drain(oneshot::Sender<VecDeque<u32>>),
    }

    thread_local! {
        static RECEIVED: Cell<u32> = const {Cell::new(0)};
        static DRAINED: Cell<u32> = const {Cell::new(0)};
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn tokio_receives() -> u32 {
        RECEIVED.with(Cell::get)
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn tokio_drains() -> u32 {
        DRAINED.with(Cell::get)
    }

    pub struct Inbox {
        session: u32,
        ingress: mpsc::UnboundedSender<SequencedEnvelope<Command>>,
        status: SequencedSnapshot<Command>,
        job: JoinHandle<()>,
    }

    impl Inbox {
        pub fn new(session: u32) -> Self {
            let (ingress, mut rx) = sequenced_unbounded::<SequencedEnvelope<Command>>();
            let status = rx.snapshot_handle();
            let job = super::EXECUTOR.with(|rt| {
                rt.spawn(async move {
                    let mut burst = VecDeque::new();
                    while let Some(command) = rx.recv().await {
                        match command {
                            Command::Ticket(id) => {
                                RECEIVED.with(|n| n.set(n.get() + 1));
                                burst.push_back(id);
                            }
                            Command::Drain(reply) => {
                                DRAINED.with(|n| n.set(n.get() + 1));
                                let _ = reply.send(std::mem::take(&mut burst));
                            }
                        }
                    }
                })
            });
            Inbox {
                session,
                ingress,
                status,
                job,
            }
        }
        pub fn push(&self, seq: u32, id: u32) -> Option<VecDeque<u32>> {
            let stamp = SeqInfo::Session {
                session_id: self.session,
                seq: u64::from(seq),
            };
            let (ack, drained) = oneshot::channel();
            self.ingress
                .send(SequencedEnvelope::new(
                    stamp,
                    Some(self.session),
                    Command::Ticket(id),
                ))
                .ok()?;
            self.ingress
                .send(SequencedEnvelope::new(
                    SeqInfo::Direct,
                    None,
                    Command::Drain(ack),
                ))
                .ok()?;
            drive(drained).ok()
        }
        pub fn pending(&self) -> usize {
            self.status
                .snapshot()
                .sessions
                .first()
                .map_or(0, |s| s.buffered_count)
        }
        pub fn expected(&self) -> u64 {
            self.status
                .snapshot()
                .sessions
                .first()
                .map_or(1, |s| s.expected_next_seq)
        }
        pub fn close(self) -> bool {
            drop(self.ingress);
            drive(self.job).is_ok()
        }
    }
}

// The current-thread runtime is driven only through self-contained turns.
// A future which needs another browser event must return to JS first.
thread_local! {
    pub(crate) static EXECUTOR: tokio::runtime::Runtime =
        tokio::runtime::Builder::new_current_thread().build().expect("Tokio current-thread runtime");
}
pub(crate) fn drive<F: std::future::Future>(future: F) -> F::Output {
    EXECUTOR.with(|rt| rt.block_on(future))
}

struct Mailbox {
    tx: sender::Sequencer,
    rx: receiver::Inbox,
    ready: VecDeque<u32>,
    running: Option<u32>,
}

#[derive(Default)]
struct Registry {
    next: u32,
    actors: BTreeMap<u32, Mailbox>,
    admitted: u32,
    completed: u32,
}

thread_local! {
    static STATE: RefCell<Registry> = RefCell::new(Registry::default());
    static DROPS: std::cell::Cell<u32> = const {std::cell::Cell::new(0)};
}

#[unsafe(no_mangle)]
pub extern "C" fn mail_open() -> i32 {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        if state.next == i32::MAX as u32 {
            return -1;
        }
        state.next += 1;
        let key = state.next;
        state.actors.insert(
            key,
            Mailbox {
                tx: sender::Sequencer::new(key),
                rx: receiver::Inbox::new(key),
                ready: VecDeque::new(),
                running: None,
            },
        );
        key as i32
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mail_close(key: u32) -> i32 {
    let removed = STATE.with(|state| state.borrow_mut().actors.remove(&key));
    match removed {
        None => 0,
        Some(m) => {
            if m.rx.close() {
                1
            } else {
                -1
            }
        }
    }
}

fn with_box(key: u32, f: impl FnOnce(&mut Mailbox) -> i32) -> i32 {
    STATE.with(|state| state.borrow_mut().actors.get_mut(&key).map(f).unwrap_or(-1))
}
#[unsafe(no_mangle)]
pub extern "C" fn mail_sequence(key: u32) -> i32 {
    with_box(key, |m| match m.tx.assign_seq(&sender::PortAddr(key)) {
        sender::SeqInfo::Session { seq, .. } => i32::try_from(seq).unwrap_or(-1),
        sender::SeqInfo::Direct => -1,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mail_admit(key: u32, seq: i32, id: i32) -> i32 {
    if seq <= 0 || id <= 0 {
        return -1;
    }
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let Some(m) = state.actors.get_mut(&key) else {
            return -1;
        };
        let Some(mut burst) = m.rx.push(seq as u32, id as u32) else {
            return -1;
        };
        let released = burst.len();
        m.ready.append(&mut burst);
        state.admitted += 1;
        released as i32
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mail_claim(key: u32) -> i32 {
    with_box(key, |m| {
        if m.running.is_some() {
            return 0;
        }
        m.running = m.ready.pop_front();
        m.running.unwrap_or(0) as i32
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mail_complete(key: u32, id: u32) -> i32 {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let Some(m) = state.actors.get_mut(&key) else {
            return -1;
        };
        if m.running != Some(id) {
            return -1;
        }
        m.running = None;
        state.completed += 1;
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mail_buffered(key: u32) -> i32 {
    with_box(key, |m| m.rx.pending() as i32)
}
#[unsafe(no_mangle)]
pub extern "C" fn mail_expected(key: u32) -> i32 {
    with_box(key, |m| m.rx.expected() as i32)
}
#[unsafe(no_mangle)]
pub extern "C" fn mail_admissions() -> u32 {
    STATE.with(|s| s.borrow().admitted)
}
#[unsafe(no_mangle)]
pub extern "C" fn mail_completions() -> u32 {
    STATE.with(|s| s.borrow().completed)
}
#[unsafe(no_mangle)]
pub extern "C" fn mail_drops() -> u32 {
    DROPS.with(|n| n.get())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_receivers_drain_despite_a_gap() {
        let a = mail_open() as u32;
        let b = mail_open() as u32;
        assert_eq!(mail_admit(a, 2, 20), 0);
        assert_eq!(mail_admit(b, 1, 51), 1);
        assert_eq!(mail_expected(a), 1);
        assert_eq!(mail_claim(b), 51);
        assert_eq!(mail_complete(b, 51), 1);
        assert_eq!(mail_admit(a, 1, 10), 2);
        assert_eq!(receiver::tokio_drains(), 3);
        assert_eq!(receiver::tokio_receives(), 3);
        assert_eq!(mail_expected(a), 3);
        assert_eq!(mail_close(a), 1);
        assert_eq!(mail_close(b), 1);
    }
    #[test]
    fn releases_fifo_and_rejects_stale_or_wrong_finish() {
        let m = mail_open();
        let k = m as u32;
        assert_eq!(mail_sequence(k), 1);
        assert_eq!(mail_sequence(k), 2);
        for i in (2..=64).rev() {
            assert_eq!(mail_admit(k, i, i), 0);
            assert_eq!(mail_admit(k, i, i + 100), 0);
        }
        assert_eq!(mail_buffered(k), 63);
        assert_eq!(mail_claim(k), 0);
        assert_eq!(mail_admit(k, 1, 1), 64);
        assert_eq!(mail_buffered(k), 0);
        assert_eq!(mail_admit(k, 1, 501), 0);
        for i in 1..=64 {
            assert_eq!(mail_claim(k), i);
            assert_eq!(mail_claim(k), 0);
            assert_eq!(mail_complete(k, (i + 1) as u32), -1);
            assert_eq!(mail_complete(k, i as u32), 1);
        }
        assert_eq!(mail_claim(k), 0);
        assert_eq!(mail_drops(), 64);
        assert_eq!(mail_close(k), 1);
        assert_eq!(mail_sequence(k), -1);
    }
}
