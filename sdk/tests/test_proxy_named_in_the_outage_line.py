"""`flight.proxy_named`: which HTTP proxy the sender's outage line names (Dec 5, 2026, the first release's small
items). It words a line only, so it must read the environment as gRPC does: each row here is a case that
`test_sender_behind_http_proxy.py` measured against a real proxy with pyarrow 26.0.1 (gRPC 1.81.1), with the way the
stream went there (through the proxy, or around it) as the answer expected here. Run on an Apple M1 Pro, Dec 2026."""

from __future__ import annotations

import pytest

from tensorquill import flight

NAME, TEST_NET, PROXY = "remote.invalid", "192.0.2.7", "http://127.0.0.1:3128"
THROUGH, AROUND = "https_proxy", None


@pytest.mark.parametrize("host, env, way", [
    (NAME, {}, THROUGH),
    (NAME, {"no_proxy": NAME}, AROUND),
    (NAME, {"no_proxy": ".invalid"}, AROUND),
    (NAME, {"no_proxy": "remote.invalid"}, AROUND),
    (NAME, {"no_proxy": "other.example, " + NAME}, AROUND),
    (NAME, {"no_grpc_proxy": NAME}, AROUND),
    (NAME, {"no_grpc_proxy": "other.example", "no_proxy": NAME}, THROUGH),  # no_grpc_proxy, when set, is the whole list
    (NAME, {"NO_PROXY": NAME}, THROUGH),  # upper case is not read
    (NAME, {"no_proxy": "*"}, THROUGH),  # no wildcard
    (TEST_NET, {"no_proxy": "192.0.2.0/24"}, AROUND),
    (TEST_NET, {"no_proxy": "192.0.3.0/24"}, THROUGH),
    (TEST_NET, {}, THROUGH),
    (NAME, {"grpc_proxy": ""}, AROUND),  # an empty grpc_proxy wins and means no proxy
    ("127.0.0.1", {}, AROUND),  # loopback is never proxied by this SDK
    ("localhost", {}, AROUND),
    # Read against gRPC 1.81.1's source by a review of Dec 5, 2026 and run against a real proxy in
    # test_review_proxy_named_against_grpc.py:
    (NAME, {"no_proxy": "other.example, "}, AROUND),  # a piece of blanks matches every host
    (NAME, {"no_proxy": "other.example,,"}, THROUGH),  # an empty piece is skipped
    (TEST_NET, {"no_proxy": TEST_NET + "/33"}, AROUND),  # more bits than the address has: all of them
    ("[2001:db8::7]", {"no_proxy": "2001:db8::/32"}, AROUND),
    ("[2001:db8::7]", {"no_proxy": "2001:db9::/32"}, THROUGH),
    ("[2001:db8::7]", {"no_proxy": "192.0.2.0/24"}, THROUGH),
])
def test_the_proxy_named_is_the_one_grpc_was_measured_to_use(host, env, way):
    assert flight.proxy_named(f"grpc://{host}:50051", {"https_proxy": PROXY, **env}) == way


@pytest.mark.parametrize("env, named", [
    ({"http_proxy": PROXY}, "http_proxy"),
    ({"grpc_proxy": PROXY, "https_proxy": "http://other:1"}, "grpc_proxy"),
    ({"https_proxy": PROXY, "http_proxy": "http://other:1"}, "https_proxy"),
    ({"https_proxy": "HTTP://127.0.0.1:3128"}, "https_proxy"),  # the scheme in either case
    ({"https_proxy": "http://user:p?ss@127.0.0.1:3128"}, None),  # gRPC ends the address at the "?": not this proxy
    ({"https_proxy": "http://user:pa/ss@127.0.0.1:3128"}, None),  # and at the "/": the user is never printed
    ({"https_proxy": "http://user:pa#ss@127.0.0.1:3128"}, None),
    ({"https_proxy": "http://127.0.0.1:3128/path?x=1"}, "https_proxy"),
    ({"HTTPS_PROXY": PROXY}, None),  # upper case is not read
    ({"https_proxy": "127.0.0.1:3128"}, None),  # only an http:// URL is taken
    ({"https_proxy": "https://127.0.0.1:3128"}, None),
    ({"https_proxy": "socks5://127.0.0.1:3128"}, None),
    ({}, None),
])
def test_the_first_variable_set_wins_and_only_an_http_url_is_taken(env, named):
    assert flight.proxy_named(f"grpcs://{NAME}:443", env) == named


def test_no_part_of_the_proxys_url_is_ever_returned():
    """Only the variable's name: a user and password can sit in any part of a proxy URL (a "/" in a password put the
    user and the start of the password in the line at b583cce2, found on Dec 5, 2026 before it reached main)."""
    for url in ("http://user:secret@proxy.example:3128/path", "http://user:se/cret@proxy.example:3128",
                "http://proxy.example:3128/?token=secret#secret", "http://secret"):
        named = flight.proxy_named(f"grpc://{NAME}:1", {"https_proxy": url})
        assert named in (None, "https_proxy")
    assert flight.proxy_named(f"grpc://{NAME}:1", {"https_proxy": "http://user:secret@proxy.example:3128"}) == "https_proxy"


def test_what_cannot_be_read_names_no_proxy():
    assert flight.proxy_named("", {"https_proxy": PROXY}) is None
    assert flight.proxy_named(f"grpc://{NAME}:1", {"https_proxy": "http://"}) is None
    assert flight.proxy_named(f"grpc://{NAME}:1", {"https_proxy": "http://user:pw@"}) is None
    assert flight.proxy_named(f"grpc://{NAME}:1", {"https_proxy": PROXY, "no_proxy": "10.0.0.0/99,,/"}) == THROUGH
