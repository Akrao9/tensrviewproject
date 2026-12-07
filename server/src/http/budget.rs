//! The bodies' budget (`HttpConfig::body_budget`): [`Budget`], the bytes the reads hold, in a shared lane and an
//! overdraft lane, the share a read takes of it ([`Grant`]), what a series holds to sort charged to the overdraft
//! lane while it is held ([`SortCharge`]), and what the budget holds at one moment ([`BudgetSeen`]).
//!
//! It uses tokio's `Notify` and `Instant`, the standard library's locks, `ReadError` for a read that waited too long,
//! and the connection state (`Shared`) a grant holds on to; nothing of the store or the routes.

use std::sync::Arc;
use std::time::Duration;

use tokio::time::Instant;

use crate::read::ReadError;

use super::Shared;

/// What the bodies' budget holds at one moment (`Api::budget_seen`): the shared lane's bytes and the
/// overdraft lane's, the answers being written that hold a share, and the bytes given back since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetSeen {
    pub used: usize,
    pub over: usize,
    pub holders: usize,
    pub given_back: u64,
}

// --- the bodies' budget -------------------------------------------------------------------------

/// The budget of bytes the reads hold (`HttpConfig::body_budget`), in two lanes. A read takes its
/// estimate in one acquisition before it builds: at most half the budget from the shared lane (`used`,
/// at most `cap`), and what is past that half from the overdraft lane (`over`), which holds at most
/// `cap` more in all, or one read's excess alone when that is larger. So a read wider than the budget
/// runs beside the others, never in their place: half the budget is always left to them. A read that
/// finds it holds more than its estimate overdraws the overdraft lane without waiting. A share is waited
/// for only by a request that holds nothing (`Holding`); no holder is cut for a waiter's sake.
pub(super) struct Budget {
    pub(super) cap: usize,
    state: std::sync::Mutex<BudgetState>,
    released: tokio::sync::Notify,
    /// Bytes given back in all: a waiter waits on while they grow (`Budget::take`).
    given_back: std::sync::atomic::AtomicU64,
}

#[derive(Default)]
pub(super) struct BudgetState {
    pub(super) used: usize,
    pub(super) over: usize,
    next: u64,
    /// The answers that hold a share, each with its connection and whether it holds overdraft (for the
    /// pace in `Retry-After`).
    pub(super) holders: Vec<(u64, std::sync::Weak<Shared>, bool)>,
}

/// A share of the budget: its part of the shared lane and of the overdraft lane.
pub(crate) struct Grant {
    budget: Arc<Budget>,
    within: usize,
    over: usize,
    id: u64,
}

impl Budget {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            cap,
            state: std::sync::Mutex::new(BudgetState::default()),
            released: tokio::sync::Notify::new(),
            given_back: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub(super) fn released_bytes(&self) -> u64 {
        self.given_back.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(super) fn lock(&self) -> std::sync::MutexGuard<'_, BudgetState> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// An estimate's two parts: at most half the budget shared, the rest overdraft.
    fn split(&self, bytes: usize) -> (usize, usize) {
        let within = bytes.min((self.cap / 2).max(1));
        (within, bytes - within)
    }

    fn fits(&self, state: &BudgetState, within: usize, over: usize) -> bool {
        state.used + within <= self.cap && (over == 0 || state.over == 0 || state.over + over <= self.cap)
    }

    fn grant(self: &Arc<Self>, state: &mut BudgetState, within: usize, over: usize) -> Grant {
        state.used += within;
        state.over += over;
        state.next += 1;
        Grant {
            budget: Arc::clone(self),
            within,
            over,
            id: state.next,
        }
    }

    /// `bytes` in its two lanes if they are free now; nothing at all for none.
    pub(super) fn try_take(self: &Arc<Self>, bytes: usize) -> Option<Grant> {
        let (within, over) = self.split(bytes);
        let mut state = self.lock();
        self.fits(&state, within, over)
            .then(|| self.grant(&mut state, within, over))
    }

    /// `bytes` in its two lanes, waited for until `until` (then `503 busy`, its `Retry-After` what the wait
    /// stood for: the seconds a holder of the overdraft lane needs at the pace its client reads, when that
    /// lane is what is not free, else the seconds waited). While shares come back the wait goes on, up to
    /// four times `busy_after`.
    pub(super) async fn take(
        self: &Arc<Self>,
        bytes: usize,
        until: Instant,
        waited: Duration,
    ) -> Result<Grant, ReadError> {
        let (within, over) = self.split(bytes);
        let began = Instant::now();
        let hard = began + 4 * waited;
        let mut until = until;
        let mut given_back = self.released_bytes();
        loop {
            let released = self.released.notified();
            tokio::pin!(released);
            released.as_mut().enable();
            let retry = {
                let mut state = self.lock();
                if self.fits(&state, within, over) {
                    return Ok(self.grant(&mut state, within, over));
                }
                let shared_fits = state.used + within <= self.cap;
                shared_fits.then(|| self.overdraft_wait(&state)).flatten()
            };
            let now = Instant::now();
            let returned = self.released_bytes();
            if returned != given_back {
                given_back = returned;
                until = until.max((now + waited).min(hard));
            }
            if now >= until {
                let waited_for = now.saturating_duration_since(began).max(waited);
                let seconds = retry.unwrap_or(waited_for).as_secs_f64().ceil().max(1.0) as u64;
                return Err(ReadError::busy(waited_for).retry_in(seconds));
            }
            let wake = until.min(now + Duration::from_millis(250));
            tokio::select! {
                _ = &mut released => {}
                _ = tokio::time::sleep_until(wake) => {}
            }
        }
    }

    /// How long the overdraft lane's holders need yet, at the pace their clients take their answers.
    fn overdraft_wait(&self, state: &BudgetState) -> Option<Duration> {
        state
            .holders
            .iter()
            .filter(|(_, _, over)| *over)
            .filter_map(|(_, connection, _)| connection.upgrade()?.time_to_finish())
            .max()
    }

    /// Gives back `within` and `over`.
    fn release(&self, within: usize, over: usize) {
        let mut state = self.lock();
        state.used = state.used.saturating_sub(within);
        state.over = state.over.saturating_sub(over);
        drop(state);
        self.given_back
            .fetch_add((within + over) as u64, std::sync::atomic::Ordering::Relaxed);
        self.released.notify_waiters();
    }
}

/// What a series holds to sort points (`read::SortHold`), charged to the overdraft lane while it is held:
/// each new most is overdrawn at once, without waiting (as `Grant::overdraw`), and all of it is given back
/// when this is dropped, after the series is built or when its request is dropped first; a charge made
/// after that (the series' thread still running) is not taken.
pub(super) struct SortCharge {
    budget: Arc<Budget>,
    charged: Arc<std::sync::Mutex<(usize, bool)>>,
}

impl SortCharge {
    pub(super) fn new(budget: &Arc<Budget>) -> Self {
        Self {
            budget: Arc::clone(budget),
            charged: Arc::new(std::sync::Mutex::new((0, false))),
        }
    }

    pub(super) fn hold(&self, cap: usize) -> crate::read::SortHold {
        let budget = Arc::clone(&self.budget);
        let charged = Arc::clone(&self.charged);
        crate::read::SortHold {
            cap,
            charge: Arc::new(move |most| {
                let mut state = budget.lock();
                let mut charged = charged.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if !charged.1 && most > charged.0 {
                    state.over += most - charged.0;
                    charged.0 = most;
                }
            }),
        }
    }
}

impl Drop for SortCharge {
    fn drop(&mut self) {
        let mut state = self.budget.lock();
        let mut charged = self.charged.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        charged.1 = true;
        let back = std::mem::take(&mut charged.0);
        state.over = state.over.saturating_sub(back);
        drop(charged);
        drop(state);
        if back > 0 {
            self.budget
                .given_back
                .fetch_add(back as u64, std::sync::atomic::Ordering::Relaxed);
            self.budget.released.notify_waiters();
        }
    }
}

impl Grant {
    pub(super) fn bytes(&self) -> usize {
        self.within + self.over
    }

    /// Takes `more` in the overdraft lane without waiting: it may go past its cap until this is given
    /// back, and no other overdraft is given meanwhile.
    pub(crate) fn overdraw(&mut self, more: usize) {
        self.budget.lock().over += more;
        self.over += more;
    }

    /// Gives back what is past `to`, the overdraft first.
    pub(super) fn shrink(&mut self, to: usize) {
        let past = self.bytes().saturating_sub(to);
        let over = past.min(self.over);
        let within = past - over;
        if past > 0 {
            self.budget.release(within, over);
            self.over -= over;
            self.within -= within;
        }
    }

    /// The answer holding this share is on `connection`, `length` bytes long (none for a stream): its
    /// client's pace is measured from now (`Shared::time_to_finish`, for `Retry-After`).
    pub(super) fn hold_on(&self, connection: &Arc<Shared>, length: Option<usize>) {
        connection.answer_starts(length);
        self.budget
            .lock()
            .holders
            .push((self.id, Arc::downgrade(connection), self.over > 0));
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        let mut state = self.budget.lock();
        state.holders.retain(|(id, _, _)| *id != self.id);
        state.used = state.used.saturating_sub(self.within);
        state.over = state.over.saturating_sub(self.over);
        drop(state);
        self.budget
            .given_back
            .fetch_add(self.bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        self.budget.released.notify_waiters();
    }
}
