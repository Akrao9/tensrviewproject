"""Independent review of b583cce2 (Dec 5, 2026): cases where flight.proxy_named was read against gRPC 1.81.1's
http_proxy_mapper.cc and uri.cc and disagreed, each run here against the real proxy and server as
test_sender_behind_http_proxy.py runs its cases. Each asserts that the helper names a proxy exactly when gRPC sent the
stream through one. Run on an Apple M1 Pro with pyarrow 26.0.1."""

from __future__ import annotations

import pytest

from connect_proxy import ConnectProxy
from tensorquill import flight
from test_sender_behind_http_proxy import BINARY, NAME, STEPS, TEST_NET, run_child, server  # noqa: F401

# The cases run against the real server, as that file's do, and are skipped with them where it is not built.
needs_server = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")


@pytest.mark.parametrize("host, env, proxy_url", [
    # gRPC splits no_proxy on ',' skipping empty pieces, then strips each: a piece of blanks becomes "", and
    # EndsWithIgnoreCase(host, "") is true, so every host goes around. The helper skips it.
    (NAME, {"no_proxy": "other.example, "}, "{url}"),
    # gRPC lower-cases the proxy URL's scheme (URI's constructor): HTTP:// is taken. The helper asks for "http://".
    (NAME, {}, "HTTP://{address}"),
    # A CIDR's bits of 32 or more mask nothing in gRPC (grpc_sockaddr_mask_bits): an exact match. The helper refuses >32.
    (TEST_NET, {"no_proxy": TEST_NET + "/33"}, "{url}"),
    # gRPC matches a CIDR block of IPv6 against an IPv6 address (ServerInCIDRRange); the helper reads IPv4 only.
    ("[2001:db8::7]", {"no_proxy": "2001:db8::/32"}, "{url}"),
    # gRPC's URI ends the authority at the first of '/', '?', '#': with a '?' in the password, the proxy gRPC tries is
    # "user:p" (and it never reaches this one); the helper ends it at '/' only and names this one.
    (NAME, {}, "http://user:p?ss@{address}"),
], ids=["blank-no_proxy-entry", "upper-case-scheme", "cidr-over-32", "ipv6-cidr", "question-mark-in-password"])
@needs_server
def test_the_proxy_named_is_the_one_grpc_used(tmp_path, server, host, env, proxy_url):  # noqa: F811
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        url = proxy_url.format(url=proxy.url(), address=proxy.address)
        full = {"https_proxy": url, **env}
        found, _, run_id = run_child(tmp_path, f"grpc://{host}:{server.port}", full, timeout=2.5)
        through = len(proxy.lines) > 0
    named = flight.proxy_named(f"grpc://{host}:{server.port}", full)
    assert (named is not None) == through, (named, through, found, server.steps(run_id) == list(range(STEPS)))


def test_a_slash_in_the_password_puts_the_user_in_the_line():
    # Not a mismatch with gRPC (whose URI parser also ends the authority at the first '/', and then tries to reach a
    # proxy named "user:pa"), but the sentence then prints the user and the start of the password.
    named = flight.proxy_named(f"grpc://{NAME}:1", {"https_proxy": "http://user:pa/ss@proxy.example:3128"})
    assert named is None or "user" not in named, named
