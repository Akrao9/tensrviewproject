//! The guard around Arrow's decode of bytes a client or a user gives (lane AR-4 of wave AR: AQ5-R1 and
//! AQ5-R2).
//!
//! `arrow-ipc` 60.1.0 panics, through `arrow-buffer`, on some malformed record batch messages: a
//! header that names buffers its body does not hold (AQ5-R1, `Buffer::slice`), or a buffer whose
//! length is not a whole number of its values (AQ5-R2, `typed_data`). Both are reached by a client's
//! `DoPut` (and, until Nov 30, 2026, by `tensorquill-server detect`'s offline reads). Validating a message
//! before Arrow reads it cannot be shown to cover everything Arrow's reader asserts, so the decode is caught instead: [`guard`] runs
//! a call under `catch_unwind` and says whether a panic inside it was raised in an Arrow crate.
//!
//! The process-wide panic hook is chained once ([`guard`] installs it on first use): a panic raised in
//! an Arrow crate during a guarded call on the same thread is not printed, since the caller turns it
//! into an error of its own. Any other panic is printed by the hook that was there before. The flag
//! the hook reads is set only for the length of one synchronous guarded call, never across an
//! `.await`, so it cannot leak to another task that runs later on the same thread. If something else
//! replaces the hook after this one was installed, a panic in Arrow is no longer known as one
//! ([`Caught::Other`]), which callers treat as they did before this guard.

use std::any::Any;
use std::cell::Cell;
use std::panic::{self, UnwindSafe};
use std::sync::Once;

thread_local! {
    /// True while a guarded call runs on this thread.
    static GUARDED: Cell<bool> = const { Cell::new(false) };
    /// Set by the hook when a panic inside the guarded call now running was raised in an Arrow crate.
    static IN_ARROW: Cell<bool> = const { Cell::new(false) };
}

/// A panic caught by [`guard`].
pub enum Caught {
    /// Raised in an Arrow crate (`arrow-*`), with its message: the decode refused the bytes. The
    /// hook did not print it.
    Arrow(String),
    /// Raised anywhere else, as it was; the hook printed it.
    Other(Box<dyn Any + Send>),
}

/// Whether `file`, a panic's location, is in one of Arrow's crates (`arrow-buffer-60.1.0/src/...` in
/// the cargo registry, `arrow-buffer/src/...` when vendored).
fn in_arrow(file: &str) -> bool {
    file.split(['/', '\\']).any(|part| part.starts_with("arrow-"))
}

fn install_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            let guarded = GUARDED.try_with(Cell::get).unwrap_or(false);
            if guarded && info.location().is_some_and(|location| in_arrow(location.file())) {
                let _ = IN_ARROW.try_with(|flag| flag.set(true));
                return;
            }
            previous(info);
        }));
    });
}

/// The message of a panic's payload, at most 200 characters.
fn text(payload: &(dyn Any + Send)) -> String {
    let text = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("a panic without a message");
    text.chars().take(200).collect()
}

/// Runs `call`, catching a panic. The caller must not use again anything `call` may have left half
/// changed (what it touched through `AssertUnwindSafe`): that is its reason for wrapping it.
pub fn guard<T>(call: impl FnOnce() -> T + UnwindSafe) -> Result<T, Caught> {
    install_hook();
    let outer = GUARDED.with(|flag| flag.replace(true));
    let outer_arrow = IN_ARROW.with(|flag| flag.replace(false));
    let result = panic::catch_unwind(call);
    let arrow = IN_ARROW.with(|flag| flag.replace(outer_arrow));
    GUARDED.with(|flag| flag.set(outer));
    result.map_err(|payload| {
        if arrow {
            Caught::Arrow(text(payload.as_ref()))
        } else {
            Caught::Other(payload)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_location_is_in_arrow_by_its_crate_folder() {
        assert!(in_arrow(
            "registry/src/index.crates.io-1949cf8c6b5b557f/arrow-buffer-60.1.0/src/buffer/immutable.rs"
        ));
        assert!(in_arrow("vendor\\arrow-ipc\\src\\reader.rs"));
        assert!(!in_arrow("src/ingest.rs"));
        assert!(!in_arrow("/rustc/abc/library/core/src/slice/index.rs"));
        assert!(!in_arrow("tests/arrow_like.rs"));
    }

    #[test]
    fn a_panic_outside_arrow_is_caught_as_other_and_the_flags_are_put_back() {
        let caught = guard(|| -> u8 { panic!("not arrow") });
        assert!(matches!(caught, Err(Caught::Other(_))));
        assert!(!GUARDED.with(Cell::get));
        assert!(!IN_ARROW.with(Cell::get));
        assert_eq!(guard(|| 7).ok(), Some(7));
    }

    #[test]
    fn a_panic_in_arrow_is_caught_as_arrow_with_its_message() {
        let caught = guard(|| arrow::buffer::Buffer::from(vec![0_u8; 8]).slice(64));
        match caught {
            Err(Caught::Arrow(text)) => assert!(text.contains("the offset of the new Buffer"), "{text}"),
            Err(Caught::Other(_)) => panic!("raised in arrow-buffer, so caught as Arrow"),
            Ok(_) => panic!("a slice past the end panics"),
        }
        assert!(!GUARDED.with(Cell::get));
    }
}
