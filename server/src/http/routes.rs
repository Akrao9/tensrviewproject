//! The read API's routes: `handle`, every request's way in (its host and origin checked, the judge's intake's paths
//! told apart, a share of the budget taken), `answer`, which reads the path and answers it, `run_path` for the paths
//! under `/v1/runs/{run_id}`, `/healthz` (`health_answer`), `/v1/status`'s `records` (`records_json`), the page's
//! files under `/ui/` (`page_answer`), and a read error as the client sees it (`error_response`).
//!
//! It uses `crate::read`'s reader and bodies, the parent's `Api`, and its siblings' answers, budget, hosts and intake.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::request::Parts;
use axum::http::{header, HeaderMap, HeaderValue, Method};
use axum::response::Response;

use crate::read::{
    parse_rank, possible_run_id, ranks_token, text_off_the_workers, Json, Pieces, Query, ReadError, RouterQuery,
    RowsQuery, RunsQuery, SeriesQuery, READ_API, STREAM_COST,
};

use super::answer::{Answer, InFlight};
use super::budget::SortCharge;
use super::connection::Connection;
use super::host::{check_host, check_origin};
use super::intake::{intake_path, judge_request};
use super::{Api, FRAME_HEADERS};

pub(super) async fn handle(
    State(api): State<Arc<Api>>,
    axum::extract::ConnectInfo(connection): axum::extract::ConnectInfo<Connection>,
    request: Request,
) -> Response {
    let in_flight = InFlight::begin(&connection);
    // The body is read on the judge's paths alone (every other path is GET), and is not `Sync`: elsewhere only the
    // head is kept.
    let (request, body) = request.into_parts();
    // The intake's two paths: with the intake on, every request on them; without it, a PUT on them (`404`, I1).
    // Everything else, other paths under `/v1/judge` among them, is answered as without the intake.
    if let Some(target) = intake_path(request.uri.path()) {
        if api.judge.is_some() || request.method == Method::PUT {
            let mut response = judge_request(&api, &request, body, target, &connection.0, in_flight).await;
            let headers = response.headers_mut();
            for (name, value) in FRAME_HEADERS {
                headers.insert(name, HeaderValue::from_static(value));
            }
            return response;
        }
    }
    let mut response = match answer(&api, &request).await {
        Ok(answer) => answer.response(Some(in_flight)),
        Err(error) => {
            // Section 2.5: the cause of an error is in the log, never in the body.
            // `/healthz` says its own, once a change (`health_answer`).
            if error.status >= 500 && error.code != "busy" && request.uri.path() != "/healthz" {
                crate::say_err!("tensorquill-server: read API {}: {error}", request.uri.path());
            }
            error_response(&error, Some(in_flight))
        }
    };
    let headers = response.headers_mut();
    for (name, value) in FRAME_HEADERS {
        // The page's own policy holds `frame-ancestors 'none'` and is kept; every other answer has none of its own.
        if name == "content-security-policy" && headers.contains_key(name) {
            continue;
        }
        headers.insert(name, HeaderValue::from_static(value));
    }
    // Every answer on the page's paths, its refusals and errors among them, says not to sniff and to send no referrer.
    if api.config.ui && crate::page::is_page_path(request.uri.path()) {
        headers.insert("x-content-type-options", HeaderValue::from_static("nosniff"));
        headers.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    }
    response
}

pub(super) fn error_response(error: &ReadError, request: Option<InFlight>) -> Response {
    let mut response = Answer {
        status: error.status,
        content_type: "application/json",
        body: error.body().into(),
        bytes: None,
        headers: Vec::new(),
        stream: None,
        budget: None,
    }
    .response(request);
    if let Some(seconds) = error.retry_after {
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from(seconds));
    }
    if error.code == "method_not_allowed" {
        response
            .headers_mut()
            .insert(header::ALLOW, HeaderValue::from_static("GET, HEAD"));
    }
    response
}

/// A path segment with its percent escapes decoded (a `%` not followed by two hex digits is kept as it is, as
/// `url` and `object_store` decode with the same crate); none when they do not make UTF-8 text.
pub(super) fn decode_segment(segment: &str) -> Option<String> {
    percent_encoding::percent_decode_str(segment)
        .decode_utf8()
        .ok()
        .map(|text| text.into_owned())
}

/// The most ranks behind and files listed and not read that `/v1/status`'s `records` names; the rest are
/// counted (`behind_more`, `listed`).
pub const RECORDS_NAMED: usize = 50;

/// `/v1/status`'s `records`: the folder reader's totals, the first ranks behind (not caught up, or held up by a
/// problem) and the first files listed and not read, from [`crate::folder::Progress::summary`].
fn records_json(progress: &crate::folder::Progress) -> Json {
    let summary = progress.summary(RECORDS_NAMED);
    let behind: Vec<Json> = summary
        .behind
        .iter()
        .map(|rank| {
            Json::obj()
                .with("run_id", rank.run_id.as_str())
                .with("rank", rank.rank)
                .with("file", rank.file.as_str())
                .with("bytes_present", rank.bytes_present)
                .with("bytes_read", rank.bytes_read)
                .with("bytes_stored", rank.bytes_stored)
                .with("problem", rank.problem.clone())
        })
        .collect();
    let listed: Vec<Json> = summary
        .listed_first
        .iter()
        .map(|listed| {
            Json::obj()
                .with("file", listed.file.as_str())
                .with("reason", listed.reason.as_str())
        })
        .collect();
    Json::obj()
        .with("listings", summary.listings)
        .with("ranks", summary.ranks)
        .with("caught_up", summary.caught_up)
        .with("bytes_present", summary.bytes_present)
        .with("bytes_read", summary.bytes_read)
        .with("bytes_stored", summary.bytes_stored)
        .with("lines_skipped", summary.lines_skipped)
        .with("lines_left_out", summary.lines_left_out)
        .with("behind", Json::Arr(behind))
        .with("behind_more", summary.behind_more)
        .with("listed", summary.listed)
        .with("listed_first", Json::Arr(listed))
}

/// `/healthz` (section 6.3): `200 ok` when the store answers within `store_retry` and still holds its
/// `store.json`, else `503 store_unavailable` with what was seen (the log has the store's own words).
pub(super) async fn health_answer(api: &Api) -> Result<Answer, ReadError> {
    let waited = api.config.store_retry;
    let outcome = match tokio::time::timeout(waited, api.reader.probe()).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(cause)) => {
            let made = api
                .health
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .made;
            let mut error = ReadError::store(&cause);
            error.message = if !cause.contains("has no store.json") {
                "the store refused the request; the server's log has the cause".into()
            } else if made {
                "the store's root holds no store.json: it was moved, deleted or wiped".into()
            } else {
                "the store has not been made yet: an ingest server makes it (tensorquill-server --store with \
                 --listen)"
                    .into()
            };
            Err(error)
        }
        Err(_) => {
            let mut error = ReadError::store(format!("no answer within {:.0} s", waited.as_secs_f64()));
            error.message = format!(
                "the store gave no answer within {:.0} s (--store-retry-seconds)",
                waited.as_secs_f64()
            );
            Err(error)
        }
    };
    // The log says each change of what `/healthz` finds, once.
    let now = match &outcome {
        Ok(()) => "the store answers".to_string(),
        Err(error) => error.message.clone(),
    };
    let mut seen = api.health.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    seen.made |= outcome.is_ok();
    let first_ok = seen.said.is_none() && outcome.is_ok();
    if seen.said.as_deref() != Some(now.as_str()) {
        if !first_ok {
            match &outcome {
                Ok(()) => crate::say_err!("tensorquill-server: /healthz: {now}"),
                Err(error) => crate::say_err!("tensorquill-server: /healthz: {error}"),
            }
        }
        seen.said = Some(now);
    }
    drop(seen);
    outcome.map(|()| Answer {
        status: 200,
        content_type: "text/plain; charset=utf-8",
        body: Pieces::from("ok".to_string()),
        bytes: None,
        headers: Vec::new(),
        stream: None,
        budget: None,
    })
}

async fn answer(api: &Api, request: &Parts) -> Result<Answer, ReadError> {
    if request.method != Method::GET && request.method != Method::HEAD {
        return Err(ReadError::new(
            405,
            "method_not_allowed",
            format!("{} is not served: every path of the read API is GET", request.method),
        ));
    }
    let path = request.uri.path();
    if path == "/healthz" {
        return health_answer(api).await;
    }
    check_host(request, &api.names)?;
    check_origin(&request.headers, &api.names)?;
    if api.config.ui && crate::page::is_page_path(path) {
        return page_answer(path, &request.headers);
    }
    let query = Query::parse(request.uri.query());
    let not_found = || ReadError::not_found("the read API has no such path");
    let segments: Vec<String> = path
        .strip_prefix('/')
        .unwrap_or(path)
        .split('/')
        .map(decode_segment)
        .collect::<Option<_>>()
        .ok_or_else(not_found)?;
    let segments: Vec<&str> = segments.iter().map(String::as_str).collect();
    match segments.as_slice() {
        ["v1", "status"] => {
            query.only(&[])?;
            let mut status = Json::obj()
                .with("version", env!("CARGO_PKG_VERSION"))
                .with("protocol", api.config.protocol)
                .with("read_api", READ_API)
                .with("store_id", api.config.store_id.clone())
                .with("catalog", api.index.catalog())
                .with("judge_intake", api.judge.is_some());
            // Only a server with a folder reader has the key: every other's body is as before.
            if let Some(progress) = &api.records {
                status = status.with("records", records_json(progress));
            }
            Ok(Answer::json(status.text()))
        }
        ["v1", "runs"] => {
            query.only(&["project", "state", "limit", "page_token"])?;
            let runs = RunsQuery {
                project: query.get("project").map(str::to_string),
                state: query.get("state").map(str::to_string),
                limit: query.int("limit", Some(100), 1, 1000)?.unwrap_or(100) as usize,
                page_token: query.get("page_token").map(str::to_string),
            };
            runs.cursor()?;
            // A listing reads each run's documents as streams of small digests (`read.rs`), a few at once:
            // its working memory is their buffers, under its permit (the formula's `max_reads × D`), and
            // it reserves nothing; a body past `SMALL_BODY` overdraws the budget once written.
            let reserve = 0;
            api.read(
                || async move { Ok((reserve, ())) },
                |(), _| async {
                    let page = match api.index.runs_page(&runs).await? {
                        Some(page) => page,
                        None => api.reader.runs_page(&runs).await?,
                    };
                    let body = text_off_the_workers(move || {
                        let mut body = Json::obj().with("runs", Json::Arr(page.items));
                        if let Some(token) = page.next_page_token {
                            body.push("next_page_token", token);
                        }
                        body
                    })
                    .await?;
                    Ok(Answer::json(body))
                },
            )
            .await
        }
        ["v1", "runs", run_id, rest @ ..] => {
            if !possible_run_id(run_id) {
                return Err(ReadError::run_not_found(run_id));
            }
            run_path(api, run_id, rest, &query).await
        }
        _ => Err(not_found()),
    }
}

/// A file of the page (`--ui`, `crate::page`), or `404` for a path under `/ui/` that names none; `304` with no body
/// when `If-None-Match` names its tag. The query string is not read.
fn page_answer(path: &str, headers: &HeaderMap) -> Result<Answer, ReadError> {
    let file = crate::page::file_for(path).ok_or_else(|| ReadError::not_found("the page has no such file"))?;
    let tag = crate::page::etag(file);
    let unchanged = headers
        .get_all(header::IF_NONE_MATCH)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .any(|value| crate::page::matches(value, tag));
    Ok(Answer {
        status: if unchanged { 304 } else { 200 },
        content_type: file.content_type,
        body: Pieces::new(),
        bytes: if unchanged { None } else { Some(file.bytes) },
        headers: vec![
            ("cache-control", "no-cache".to_string()),
            ("etag", tag.to_string()),
            ("content-security-policy", crate::page::PAGE_CSP.to_string()),
            ("x-content-type-options", "nosniff".to_string()),
            ("referrer-policy", "no-referrer".to_string()),
        ],
        stream: None,
        budget: None,
    })
}

/// What a read of a run's summary reserves: nothing (its digests' buffers are under its permit, the
/// formula's `max_reads × D`; a body past `SMALL_BODY` overdraws the budget once written).
const SUMMARY_RESERVE: usize = 0;

async fn run_path(api: &Api, run_id: &str, rest: &[&str], query: &Query) -> Result<Answer, ReadError> {
    let reader = &api.reader;
    let found = |text: Option<String>| text.map(Answer::json);
    let summary = || async move { Ok((SUMMARY_RESERVE, ())) };
    match rest {
        [] => {
            query.only(&[])?;
            api.read(summary, |(), _| async {
                if let Some(answer) = found(api.index.run(run_id).await?) {
                    return Ok(answer);
                }
                found(reader.run_json(run_id).await?).ok_or_else(|| ReadError::run_not_found(run_id))
            })
            .await
        }
        ["ranks"] => {
            query.only(&["limit", "page_token"])?;
            let limit = query.int("limit", Some(1000), 1, 10_000)?.unwrap_or(1000) as usize;
            let after = ranks_token(run_id, query.get("page_token"))?;
            api.read(
                || async move { Ok((SUMMARY_RESERVE, ())) },
                |(), _| async move {
                    if let Some(answer) = found(api.index.ranks_page(run_id, limit, after).await?) {
                        return Ok(answer);
                    }
                    found(reader.ranks_json(run_id, limit, after).await?)
                        .ok_or_else(|| ReadError::run_not_found(run_id))
                },
            )
            .await
        }
        ["status"] => {
            query.only(&[])?;
            // The status is written as it is stored, compact, as it is read (`read::DocumentStream`): its
            // cost is a few pieces, whatever its size.
            api.read(
                || async move {
                    reader
                        .status_size(run_id)
                        .await?
                        .ok_or_else(|| ReadError::run_not_found(run_id))?;
                    Ok((STREAM_COST, ()))
                },
                |(), _| async move { Ok(Answer::streamed(reader.status_stream(run_id).await?)) },
            )
            .await
        }
        ["incidents"] => {
            query.only(&[])?;
            api.read(summary, |(), _| async {
                if let Some(answer) = found(api.index.incidents(run_id).await?) {
                    return Ok(answer);
                }
                found(reader.incidents_json(run_id).await?).ok_or_else(|| ReadError::run_not_found(run_id))
            })
            .await
        }
        ["ranks", rank, "report"] => {
            let rank = parse_rank(rank)?;
            query.only(&[])?;
            // A report is written from the store as it is stored, compact, as it is read, on either path
            // (the catalog's copy is the same document rewritten): its cost is a few pieces.
            api.read(
                || async move { Ok((STREAM_COST, ())) },
                |(), _| async move {
                    if reader.run_folders(run_id).await?.is_none() {
                        return Err(ReadError::run_not_found(run_id));
                    }
                    if !reader.has_rank(run_id, rank).await? {
                        return Err(ReadError::rank_not_found(run_id, rank));
                    }
                    reader
                        .report_stream(run_id, rank)
                        .await?
                        .map(Answer::streamed)
                        .ok_or_else(|| {
                            ReadError::not_found(format!("rank {rank} of run {run_id:?} has no incidents.json yet"))
                        })
                },
            )
            .await
        }
        ["ranks", rank, "router"] => {
            let rank = parse_rank(rank)?;
            let router = RouterQuery::parse(query)?;
            let router = &router;
            api.read(
                || async move {
                    if reader.run_folders(run_id).await?.is_none() {
                        return Err(ReadError::run_not_found(run_id));
                    }
                    if !reader.has_rank(run_id, rank).await? {
                        return Err(ReadError::rank_not_found(run_id, rank));
                    }
                    let prepared = reader.router_estimate(run_id, rank, router).await?;
                    Ok((prepared.cost(), prepared))
                },
                |prepared, _| async move {
                    Ok(Answer::json(
                        reader.router_prepared(router, api.held(run_id, rank), prepared).await?,
                    ))
                },
            )
            .await
        }
        ["ranks", rank, what @ ("series" | "rows")] => {
            let rank = parse_rank(rank)?;
            let checked = || async move {
                if reader.run_folders(run_id).await?.is_none() {
                    return Err(ReadError::run_not_found(run_id));
                }
                if !reader.has_rank(run_id, rank).await? {
                    return Err(ReadError::rank_not_found(run_id, rank));
                }
                Ok(())
            };
            if *what == "series" {
                let series = SeriesQuery::parse(query)?;
                let series = &series;
                api.read(
                    || async move {
                        checked().await?;
                        let prepared = reader.series_estimate(run_id, rank, series).await?;
                        Ok((prepared.cost(), prepared))
                    },
                    |prepared, _| async move {
                        let charge = SortCharge::new(&api.budget);
                        let body = reader
                            .series_prepared(
                                run_id,
                                rank,
                                series,
                                api.held(run_id, rank),
                                prepared,
                                charge.hold(api.budget.cap),
                            )
                            .await;
                        drop(charge);
                        Ok(Answer::json(body?))
                    },
                )
                .await
            } else {
                let rows = RowsQuery::parse(query)?;
                let rows = &rows;
                api.read(
                    || async move {
                        checked().await?;
                        let prepared = reader.rows_estimate(run_id, rank, rows).await?;
                        Ok((prepared.cost(), prepared))
                    },
                    |prepared, _| async move {
                        Ok(Answer::json(
                            reader
                                .rows_prepared(run_id, rank, rows, api.held(run_id, rank), prepared)
                                .await?,
                        ))
                    },
                )
                .await
            }
        }
        _ => Err(ReadError::not_found(
            "the read API has no such path under /v1/runs/{run_id}",
        )),
    }
}
