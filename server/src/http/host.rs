//! The hosts the read API answers (D23, Q23, Q24): the names that pass with any port ([`ALLOWED_HOSTS`]), a name
//! for `--allow-host` (`allow_host_name`), a host as a `Host` header or a target's authority gives it
//! (`host_name`), an `Origin`'s host (`origin_name`), and the checks of a request's host and origin
//! (`check_host`, `check_origin`).
//!
//! It uses the `http` crate's request parts and headers, the parent's `Api` for the names it allows, and the
//! answers of its sibling `answer`.

use axum::http::request::Parts;
use axum::http::{header, HeaderMap};

use crate::read::ReadError;

/// The `Host` names that pass with any port or none, compared without regard to case (Q23).
pub const ALLOWED_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "[::1]"];

/// A name for `--allow-host`: a host as a `Host` header names it, without a port (`box.lan`,
/// `[fe80::1]`), lowercased.
pub fn allow_host_name(name: &str) -> Result<String, String> {
    let wanted = name.trim().to_ascii_lowercase();
    match host_name(&wanted) {
        Some(parsed) if parsed == wanted && !parsed.contains('/') && !parsed.chars().any(char::is_whitespace) => {
            Ok(parsed)
        }
        _ => Err(format!(
            "--allow-host {name:?}: give a host name without a port, such as box.lan or [fe80::1]"
        )),
    }
}

/// A host as a `Host` header or a target's authority gives it, lowercased, an IPv6 address in its
/// brackets; none for one that does not parse (a port that is not a number, an empty name, user
/// information). A trailing dot parses, and names no allowed host. The rule of `_host_name` in
/// `sdk/tests/test_wave_an_contract.py`.
pub fn host_name(value: &str) -> Option<String> {
    let text = value.trim().to_ascii_lowercase();
    if text.contains('@') {
        return None;
    }
    let (name, rest) = if text.starts_with('[') {
        let end = text.find(']')?;
        (&text[..=end], &text[end + 1..])
    } else {
        match text.find(':') {
            Some(at) => (&text[..at], &text[at..]),
            None => (text.as_str(), ""),
        }
    };
    if !rest.is_empty() {
        let port = rest.strip_prefix(':')?;
        if port.is_empty() || !port.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
    }
    (!name.is_empty()).then(|| name.to_string())
}

/// An `Origin`'s host (RFC 6454's serialization: `scheme "://" host [":" port]`) when its scheme is
/// `http` or `https`, by the same rule as a `Host` ([`host_name`]); none for `null`, another scheme, or an
/// origin with a path.
pub fn origin_name(value: &str) -> Option<String> {
    let text = value.trim();
    let lower = text.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))?;
    if rest.contains('/') || rest.contains('?') || rest.contains('#') {
        return None;
    }
    host_name(rest)
}

/// The request's host, allowed (D23, Q23): the target's authority when the target is in absolute form
/// (RFC 9112, section 3.2.2), else the one `Host` header. None, several `Host` headers, or a host that
/// does not parse is `400 bad_request` (section 3.2); a host not allowed is `403 host_not_allowed`.
pub(super) fn check_host(request: &Parts, names: &[String]) -> Result<(), ReadError> {
    let text = match request.uri.authority() {
        Some(authority) => authority.as_str().to_string(),
        None => {
            let mut hosts = request.headers.get_all(header::HOST).iter();
            let (Some(host), None) = (hosts.next(), hosts.next()) else {
                return Err(ReadError::new(400, "bad_request", "a request needs one Host header"));
            };
            host.to_str()
                .map_err(|_| ReadError::new(400, "bad_request", "the Host header is not text"))?
                .to_string()
        }
    };
    let name = host_name(&text)
        .ok_or_else(|| ReadError::new(400, "bad_request", format!("the host {text:?} does not parse")))?;
    if names.contains(&name) {
        return Ok(());
    }
    Err(ReadError::new(
        403,
        "host_not_allowed",
        format!("the host {text:?} is not one this server answers: localhost, 127.0.0.1, [::1], or a name given with --allow-host"),
    ))
}

/// An `Origin`, when the request has one, names an allowed host (Q24); `Origin: null` does not.
pub(super) fn check_origin(headers: &HeaderMap, names: &[String]) -> Result<(), ReadError> {
    let mut origins = headers.get_all(header::ORIGIN).iter();
    let Some(origin) = origins.next() else {
        return Ok(());
    };
    let text = origin.to_str().unwrap_or("");
    let allowed = origins.next().is_none() && origin_name(text).is_some_and(|name| names.contains(&name));
    if allowed {
        return Ok(());
    }
    Err(ReadError::new(
        403,
        "origin_not_allowed",
        format!("Origin {text:?} is not a page this server answers"),
    ))
}
