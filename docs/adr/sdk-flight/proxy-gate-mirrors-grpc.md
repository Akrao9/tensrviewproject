# The proxy gate copies gRPC 1.81.1's own reading of the proxy variables, character for character

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

pyarrow 26.0.1 carries gRPC v1.81.1. The sender decides which proxy gRPC would use, and refuses some values before connecting, so its reading must match gRPC's, not Python's.

## Decision

_SCHEME_CHARS and _QUERY_CHARS are what gRPC's URI parser takes (src/core/util/uri.cc at grpc v1.81.1): a scheme of letters, digits, "+", "-" and "." starting with a letter; a query or fragment of RFC 3986's unreserved and sub-delims characters, ":", "@", "/", "?" and "%". _ASCII_BLANKS is what absl::StripAsciiWhitespace and absl::SimpleAtoi take for blanks. GRPC_ADDRESS_HTTP_PROXY is gRPC's address proxy (`HttpProxyMapper::MapAddress`): an address and port, used for an endpoint whose resolved address is in GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES; both are read in upper case only. When a proxy variable holds a user part, the only proxy host the SDK sends through is a plain host and port (_PLAIN_HOST): a DNS name of letters, digits, hyphens and dots (an IPv4 address among them), or an IPv6 address in brackets, with an optional ":" and port of digits.

## Consequences

A gRPC upgrade in pyarrow may change these rules; tests/test_proxy_values_grpc_refuses.py, test_proxy_gate.py and test_review_proxy_named_against_grpc.py hold them against gRPC.

## Where

- sdk/src/tensorquill/flight_proxy.py
