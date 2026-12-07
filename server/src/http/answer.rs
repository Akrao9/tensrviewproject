//! An answer of the read API and its body: [`Answer`], its status, its content type and its body with its share of the
//! bodies' budget, a body handed out in pieces of `BODY_CHUNK` bytes ([`HeldBody`]) or written as it is read
//! ([`HeldStream`]), each holding its request's place on its connection ([`InFlight`]) until it ends.
//!
//! It uses the budget of its sibling `budget`, the connection state of `connection`, and axum's body type.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::{Body, Bytes};
use axum::http::header;
use axum::response::Response;

use crate::read::{DocumentStream, Pieces};

use super::budget::Grant;
use super::connection::{Connection, Shared};

/// The pieces a body is handed to the connection in.
const BODY_CHUNK: usize = 64 * 1024;

/// A body at most this long holds no share of the bodies' budget once built (the formula's
/// `max_connections × SMALL_BODY`): listings, statuses, small reports, errors.
pub const SMALL_BODY: usize = 1024 * 1024;

/// A body handed out in pieces. It holds the request's place on its connection and, for a large body, its
/// share of the bodies' budget, both given up when it is dropped: when hyper has taken its last piece, or
/// the connection is gone. The budget is given back then; the request ends at the connection's next
/// flush (`Shared::taken`), which makes the connection idle.
pub(super) struct HeldBody {
    pub(super) chunks: VecDeque<Bytes>,
    pub(super) _budget: Option<Grant>,
    pub(super) _request: Option<InFlight>,
}

impl futures::Stream for HeldBody {
    type Item = Result<Bytes, std::convert::Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(self.chunks.pop_front().map(Ok))
    }
}

/// A request in progress on its connection; when dropped (with its body), it ends at the next flush.
pub(super) struct InFlight(Arc<Shared>);

impl InFlight {
    pub(super) fn begin(connection: &Connection) -> Self {
        connection.0.begin();
        Self(Arc::clone(&connection.0))
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.taken();
    }
}

/// An answer: its status, its content type and its body, and its share of the bodies' budget when it is
/// large.
pub(super) struct Answer {
    pub(super) status: u16,
    pub(super) content_type: &'static str,
    pub(super) body: Pieces,
    /// A body compiled into the binary (a file of the page), sent in place of `body`.
    pub(super) bytes: Option<&'static [u8]>,
    /// Headers of its own beside the content type and length (the page's).
    pub(super) headers: Vec<(&'static str, String)>,
    /// A body written as it is read from the store (a status, a report): sent in chunks, with no
    /// `Content-Length`, its share of the budget a few pieces.
    pub(super) stream: Option<(DocumentStream, u64)>,
    pub(super) budget: Option<Grant>,
}

impl Answer {
    pub(super) fn json(body: impl Into<Pieces>) -> Self {
        Self {
            status: 200,
            content_type: "application/json",
            body: body.into(),
            bytes: None,
            headers: Vec::new(),
            stream: None,
            budget: None,
        }
    }

    pub(super) fn streamed(stream: (DocumentStream, u64)) -> Self {
        Self {
            stream: Some(stream),
            ..Self::json(String::new())
        }
    }

    pub(super) fn response(self, request: Option<InFlight>) -> Response {
        if let Some((stream, length)) = self.stream {
            if let (Some(grant), Some(request)) = (&self.budget, &request) {
                grant.hold_on(&request.0, Some(length as usize));
            }
            let body = Body::from_stream(HeldStream {
                stream,
                _budget: self.budget,
                _request: request,
            });
            // The length is the compact text's, counted by the first read of the same version.
            return Response::builder()
                .status(self.status)
                .header(header::CONTENT_TYPE, self.content_type)
                .header(header::CONTENT_LENGTH, length)
                .body(body)
                .unwrap_or_else(|_| Response::new(Body::empty()));
        }
        let pieces: Vec<Bytes> = match self.bytes {
            Some(bytes) => vec![Bytes::from_static(bytes)],
            None => self.body.into_pieces().into_iter().map(Bytes::from).collect(),
        };
        let length: usize = pieces.iter().map(Bytes::len).sum();
        let mut chunks = VecDeque::new();
        for bytes in pieces {
            for at in (0..bytes.len()).step_by(BODY_CHUNK) {
                chunks.push_back(bytes.slice(at..(at + BODY_CHUNK).min(bytes.len())));
            }
        }
        if let (Some(grant), Some(request)) = (&self.budget, &request) {
            grant.hold_on(&request.0, Some(length));
        }
        let body = Body::from_stream(HeldBody {
            chunks,
            _budget: self.budget,
            _request: request,
        });
        let mut builder = Response::builder()
            .status(self.status)
            .header(header::CONTENT_TYPE, self.content_type);
        // A 304 has no body, and a length there would name the file's (RFC 9110, section 8.6): none is sent.
        if self.status != 304 {
            builder = builder.header(header::CONTENT_LENGTH, length);
        }
        for (name, value) in self.headers {
            builder = builder.header(name, value);
        }
        builder.body(body).unwrap_or_else(|_| Response::new(Body::empty()))
    }
}

/// A body written as it is read, holding its share and its request's place until it ends; a failure
/// of the store midway ends the body short, and hyper closes the connection.
struct HeldStream {
    stream: DocumentStream,
    _budget: Option<Grant>,
    _request: Option<InFlight>,
}

impl futures::Stream for HeldStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.stream.poll_recv(cx)
    }
}
