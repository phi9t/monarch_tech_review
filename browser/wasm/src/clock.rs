//! Browser deadlines. Park a Tokio task, return to JS, resume on a host event.
use crate::mail::{EXECUTOR, drive};
use std::{cell::RefCell, collections::BTreeMap};
use tokio::{sync::oneshot, task::JoinHandle};

struct Wait {
    wake: oneshot::Sender<i32>,
    task: JoinHandle<i32>,
}
#[derive(Default)]
struct Alarms {
    next: i32,
    waiting: BTreeMap<i32, Wait>,
}

thread_local! {
    static ALARMS:RefCell<Alarms>=RefCell::new(Alarms::default());
}

#[unsafe(no_mangle)]
pub extern "C" fn tokio_arm() -> i32 {
    ALARMS.with(|state| {
        let mut s = state.borrow_mut();
        if s.next == i32::MAX {
            return -1;
        }
        s.next += 1;
        let id = s.next;
        let (wake, signal) = oneshot::channel();
        let (started, armed) = oneshot::channel();
        let task = EXECUTOR.with(|rt| {
            rt.spawn(async move {
                let _ = started.send(());
                signal.await.unwrap_or(-1)
            })
        });
        // This ack is produced by the first poll, before the external wait.
        if drive(armed).is_err() {
            return -1;
        }
        s.waiting.insert(id, Wait { wake, task });
        id
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn tokio_waiting() -> i32 {
    ALARMS.with(|s| s.borrow().waiting.len() as i32)
}

#[unsafe(no_mangle)]
pub extern "C" fn tokio_signal(id: i32, value: i32) -> i32 {
    let alarm = ALARMS.with(|s| s.borrow_mut().waiting.remove(&id));
    let Some(Wait { wake, task }) = alarm else {
        return -1;
    };
    if value < 0 {
        drop(wake)
    } else if wake.send(value).is_err() {
        return -1;
    }
    drive(task).unwrap_or(-1)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn event_resumes_one_parked_task_exactly_once() {
        let a = tokio_arm();
        let b = tokio_arm();
        assert_eq!(tokio_waiting(), 2);
        assert_eq!(tokio_signal(b, 99), 99);
        assert_eq!(tokio_signal(b, 99), -1);
        assert_eq!(tokio_waiting(), 1);
        assert_eq!(tokio_signal(a, -1), -1);
        assert_eq!(tokio_waiting(), 0);
    }
}
