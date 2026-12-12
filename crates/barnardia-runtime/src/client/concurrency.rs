use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Cooperative cancellation shared across a single execution's HTTP attempts.
#[derive(Clone, Debug)]
pub struct CancellationToken(tokio::sync::watch::Sender<bool>);

impl Default for CancellationToken {
    fn default() -> Self {
        Self(tokio::sync::watch::channel(false).0)
    }
}

impl CancellationToken {
    pub fn cancel(&self) {
        self.0.send_replace(true);
    }
    pub fn is_cancelled(&self) -> bool {
        *self.0.borrow()
    }
    pub(super) async fn cancelled(&self) {
        let mut receiver = self.0.subscribe();
        if *receiver.borrow_and_update() {
            return;
        }
        let _ = receiver.changed().await;
    }
}

pub(super) struct ConcurrencyGate {
    active: Mutex<usize>,
    changed: Condvar,
    maximum: usize,
}

pub(super) struct HttpPermit<'a>(&'a ConcurrencyGate);

impl Drop for HttpPermit<'_> {
    fn drop(&mut self) {
        let mut active = self.0.active.lock().unwrap_or_else(|e| e.into_inner());
        *active -= 1;
        self.0.changed.notify_one();
    }
}

impl ConcurrencyGate {
    pub(super) fn new(maximum: usize) -> Self {
        Self {
            active: Mutex::new(0),
            changed: Condvar::new(),
            maximum,
        }
    }

    pub(super) fn acquire(
        &self,
        started: Instant,
        deadline: Duration,
        cancellation: Option<&CancellationToken>,
    ) -> Option<HttpPermit<'_>> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let remaining = deadline.saturating_sub(started.elapsed());
            if remaining.is_zero() || cancellation.is_some_and(CancellationToken::is_cancelled) {
                return None;
            }
            if *active < self.maximum {
                *active += 1;
                return Some(HttpPermit(self));
            }
            let wait = remaining.min(if cancellation.is_some() {
                Duration::from_millis(50)
            } else {
                Duration::from_secs(86_400)
            });
            let (next, _) = self
                .changed
                .wait_timeout(active, wait)
                .unwrap_or_else(|e| e.into_inner());
            active = next;
        }
    }
}
