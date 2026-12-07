//! The judge's intake as the read API serves it (one-engine contract I1 to I7): [`Judge`], where what is given goes,
//! the token and the one body at a time; the intake's two paths (`JudgeTarget`, `intake_path`), the token's check
//! (`authorized`), a body read whole within its limits (`read_judge_body`), and the answers (`judge_request`,
//! `judge_answer`).
//!
//! It uses `crate::judge`'s intake and token, the answers of its sibling `answer`, the connection of `connection`,
//! the path decoding and error answer of `routes`, and the parent's `Api` and host checks.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::request::Parts;
use axum::http::{header, HeaderMap, HeaderValue, Method};
use axum::response::Response;
use tokio::sync::Semaphore;
use tokio::time::Instant;

use crate::judge::{JudgeIntake, JudgeToken, BODY_CAP};
use crate::read::{parse_rank, Query, ReadError};

use super::answer::{HeldBody, InFlight, SMALL_BODY};
use super::connection::Shared;
use super::routes::{decode_segment, error_response};
use super::{check_host, check_origin, Api};

/// The judge's intake as the API serves it: where what is given goes, the token, and the one body at a time.
pub(super) struct Judge {
    pub(super) intake: Arc<dyn JudgeIntake>,
    pub(super) token: JudgeToken,
    pub(super) bodies: Arc<Semaphore>,
    /// Whether the line that the intake refuses calls while the server stops has been written.
    pub(super) said_stopping: std::sync::atomic::AtomicBool,
}

/// How long the intake waits for the next piece of a body before it gives up on it (`408`, the connection closed).
pub const JUDGE_BODY_IDLE: Duration = Duration::from_secs(5);

/// The longest the intake reads one body (`408` past it): 64 MiB comes over loopback in well under a second.
pub const JUDGE_BODY_WHOLE: Duration = Duration::from_secs(60);

/// What a judge's request is for: one of the intake's two paths, with the run ID and the rank as the path gives them.
pub(super) enum JudgeTarget {
    Report(String, String),
    CrossRank(String),
}

/// The intake path a request's path names, decoded as [`answer`] decodes paths; none for any other path, which the
/// read API answers as it does without the intake.
pub(super) fn intake_path(path: &str) -> Option<JudgeTarget> {
    let segments: Vec<String> = path
        .strip_prefix('/')?
        .split('/')
        .map(decode_segment)
        .collect::<Option<_>>()?;
    let segments: Vec<&str> = segments.iter().map(String::as_str).collect();
    match segments.as_slice() {
        ["v1", "judge", "runs", run_id, "ranks", rank, "report"] => {
            Some(JudgeTarget::Report(run_id.to_string(), rank.to_string()))
        }
        ["v1", "judge", "runs", run_id, "cross-rank"] => Some(JudgeTarget::CrossRank(run_id.to_string())),
        _ => None,
    }
}

/// Whether the request carries the judge's token: one `Authorization` header whose scheme is `Bearer` (in any
/// case) and whose credentials are the token, compared in constant time.
fn authorized(headers: &HeaderMap, token: &JudgeToken) -> bool {
    let mut values = headers.get_all(header::AUTHORIZATION).iter();
    let (Some(value), None) = (values.next(), values.next()) else {
        return false;
    };
    let bytes = value.as_bytes();
    let Some(space) = bytes.iter().position(|byte| *byte == b' ') else {
        return false;
    };
    let (scheme, rest) = bytes.split_at(space);
    if !scheme.eq_ignore_ascii_case(b"bearer") {
        return false;
    }
    let start = rest.iter().position(|byte| *byte != b' ').unwrap_or(rest.len());
    token.matches(&rest[start..])
}

/// A request on one of the intake's paths answered (one-engine contract I1 to I7): `204` with no body once the intake
/// took it, or the error. Every answer to a `PUT` closes its connection (the module's "The judge's intake"); a body
/// that was not read and is at most [`SMALL_BODY`] is read first, for at most a second.
pub(super) async fn judge_request(
    api: &Api,
    request: &Parts,
    body: Body,
    target: JudgeTarget,
    shared: &Arc<Shared>,
    in_flight: InFlight,
) -> Response {
    let put = request.method == Method::PUT;
    let mut body = Some(body);
    let outcome = judge_answer(api, request, &mut body, target, shared).await;
    if let Some(rest) = body.take() {
        let declared = request
            .headers
            .get(header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok()?.parse::<usize>().ok());
        if declared.is_some_and(|length| length <= SMALL_BODY) {
            let _ = tokio::time::timeout(
                Duration::from_secs(1),
                read_judge_body(api, rest, declared.map(|length| length as u64), SMALL_BODY, shared),
            )
            .await;
        }
    }
    let mut response = match outcome {
        Ok(()) => Response::builder()
            .status(204)
            .body(Body::from_stream(HeldBody {
                chunks: VecDeque::new(),
                _budget: None,
                _request: Some(in_flight),
            }))
            .unwrap_or_else(|_| Response::new(Body::empty())),
        Err(error) => {
            if error.code == "stopping" {
                // One line a stop, however many calls it refuses.
                if let Some(judge) = &api.judge {
                    if !judge.said_stopping.swap(true, std::sync::atomic::Ordering::SeqCst) {
                        crate::say_err!(
                            "tensorquill-server: the judge's intake refuses calls from now: the server is stopping"
                        );
                    }
                }
            } else if error.status >= 500 && error.code != "busy" {
                crate::say_err!("tensorquill-server: judge intake {}: {error}", request.uri.path());
            }
            let mut response = error_response(&error, Some(in_flight));
            let headers = response.headers_mut();
            if error.status == 401 {
                headers.insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            }
            if error.code == "method_not_allowed" {
                headers.insert(header::ALLOW, HeaderValue::from_static("PUT"));
            }
            response
        }
    };
    if put {
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("close"));
    }
    response
}

fn body_cut() -> ReadError {
    ReadError::new(400, "bad_request", "the connection ended inside the body")
}

/// How long the rest of a body may take to come through hyper once the client has ended its side: what was sent
/// before the end is already read, so a body still not whole after this was cut by the client's end.
const JUDGE_BODY_AFTER_END: Duration = Duration::from_millis(250);

/// A judge's body read whole: `413` past `cap`; `400` when the client ends its side inside it (the body not
/// whole within [`JUDGE_BODY_AFTER_END`] of its end); `408` when no piece of it comes for [`JUDGE_BODY_IDLE`] or it is
/// not whole within [`JUDGE_BODY_WHOLE`]; `503 stopping` when the read API stops meanwhile. Room for a declared length
/// is taken at once, so the buffer is never grown by doubling.
///
/// The client's end of input is never passed to hyper here: as for every request, it reaches hyper only once the
/// answer is written (the module's "Pipelined requests"), so a body sent whole and then followed by a half-close is
/// answered whole. The read watches for the end itself (`Shared::ended`) and gives up the body only if the body is
/// then not whole.
async fn read_judge_body(
    api: &Api,
    body: Body,
    declared: Option<u64>,
    cap: usize,
    shared: &Arc<Shared>,
) -> Result<Vec<u8>, ReadError> {
    use futures::StreamExt;
    let mut closing = api.closing.subscribe();
    let stopped = async move {
        let _ = closing.wait_for(|closing| *closing).await;
    };
    tokio::pin!(stopped);
    let mut ended = shared.ended.subscribe();
    let mut ended_at: Option<Instant> = None;
    let whole = Instant::now() + JUDGE_BODY_WHOLE;
    let mut stream = body.into_data_stream();
    let mut out = Vec::with_capacity(declared.map_or(0, |length| length.min(cap as u64) as usize));
    loop {
        let mut until = (Instant::now() + JUDGE_BODY_IDLE).min(whole);
        if let Some(at) = ended_at {
            until = until.min(at + JUDGE_BODY_AFTER_END);
        }
        let next = tokio::select! {
            biased;
            () = &mut stopped => return Err(stopping()),
            next = tokio::time::timeout_at(until, stream.next()) => next,
            _ = ended.wait_for(|ended| *ended), if ended_at.is_none() => {
                ended_at = Some(Instant::now());
                continue;
            }
        };
        match next {
            Err(_) if ended_at.is_some() => return Err(body_cut()),
            Err(_) => {
                let why = if Instant::now() >= whole {
                    format!("the body was not whole within {} s", JUDGE_BODY_WHOLE.as_secs())
                } else {
                    format!("nothing of the body came for {} s", JUDGE_BODY_IDLE.as_secs())
                };
                return Err(ReadError::new(408, "request_timeout", why));
            }
            Ok(None) => return Ok(out),
            Ok(Some(Err(_))) => return Err(body_cut()),
            Ok(Some(Ok(piece))) => {
                if out.len() + piece.len() > cap {
                    return Err(too_large());
                }
                out.extend_from_slice(&piece);
            }
        }
    }
}

fn stopping() -> ReadError {
    let mut error = ReadError::new(503, "stopping", "the server is stopping");
    error.retry_after = Some(1);
    error
}

fn too_large() -> ReadError {
    ReadError::new(
        413,
        "too_large",
        format!(
            "the body is larger than the judge's intake takes ({} MiB)",
            BODY_CAP >> 20
        ),
    )
}

fn refused(refusal: crate::judge::Refusal) -> ReadError {
    ReadError::new(refusal.status, refusal.code, refusal.message)
}

async fn judge_answer(
    api: &Api,
    request: &Parts,
    body: &mut Option<Body>,
    target: JudgeTarget,
    shared: &Arc<Shared>,
) -> Result<(), ReadError> {
    // Without a token the two paths are not there (I1): a PUT is `404` whatever else it carries.
    let Some(judge) = &api.judge else {
        return Err(ReadError::not_found("the read API has no such path"));
    };
    check_host(request, &api.names)?;
    check_origin(&request.headers, &api.names)?;
    if !authorized(&request.headers, &judge.token) {
        return Err(ReadError::new(
            401,
            "unauthorized",
            "the judge's paths need the judge's token: Authorization: Bearer <token>",
        ));
    }
    if request.method != Method::PUT {
        return Err(ReadError::new(
            405,
            "method_not_allowed",
            format!("{} is not served: the judge's paths take PUT", request.method),
        ));
    }
    let rank = match &target {
        JudgeTarget::Report(_, rank) => Some(parse_rank(rank)?),
        JudgeTarget::CrossRank(_) => None,
    };
    Query::parse(request.uri.query()).only(&[])?;
    let declared = request
        .headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok()?.parse::<u64>().ok());
    if declared.is_some_and(|length| length > BODY_CAP as u64) {
        return Err(too_large());
    }
    let waited = api.config.busy_after;
    let mut closing = api.closing.subscribe();
    let permit = tokio::select! {
        biased;
        _ = closing.wait_for(|closing| *closing) => return Err(stopping()),
        permit = tokio::time::timeout(waited, Arc::clone(&judge.bodies).acquire_owned()) => permit,
    };
    let _one = permit
        .map_err(|_| {
            let mut error = ReadError::new(
                503,
                "busy",
                format!(
                    "another of the judge's calls held the intake for the {:.1} s waited; try again",
                    waited.as_secs_f64()
                ),
            );
            error.retry_after = Some(1);
            error
        })?
        .map_err(ReadError::internal)?;
    let text = read_judge_body(api, body.take().unwrap_or_default(), declared, BODY_CAP, shared).await?;
    match (target, rank) {
        (JudgeTarget::Report(run_id, _), Some(rank)) => judge.intake.put_report(&run_id, rank, text).await,
        (target, _) => {
            let value: serde_json::Value = serde_json::from_slice(&text)
                .map_err(|error| ReadError::new(400, "bad_request", format!("the body is not JSON: {error}")))?;
            drop(text);
            let (JudgeTarget::CrossRank(run_id) | JudgeTarget::Report(run_id, _)) = target;
            judge.intake.put_cross_rank(&run_id, value).await
        }
    }
    .map_err(refused)
}
