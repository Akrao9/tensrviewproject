"""Proxy values gRPC's own code reads, held against gRPC by runs (lane X2 of the first release's fixes, Dec 5, 2026):
which values gRPC's URI parser refuses, for which the sender and the heartbeat turn the proxy off so that gRPC's own
line, which prints the whole value, is not written; how gRPC reads the bits of a CIDR block in no_proxy; when it sends
a stream through GRPC_ADDRESS_HTTP_PROXY, which proxy_named then names; a GRPC_ADDRESS_HTTP_PROXY that is not an
address, which gRPC also prints whole; and the warning said once when GRPC_TRACE would print the proxy's user and
password.

What was read: gRPC's src/core/util/uri.cc (URI::Parse), src/core/handshaker/http_connect/http_proxy_mapper.cc
(GetHttpProxyServer, MapName, MapAddress, AddressIncluded), src/core/lib/address_utils/parse_address.cc and
sockaddr_utils.cc, at grpc v1.81.1, the gRPC pyarrow 26.0.1 carries. Every run here is a child process with pyarrow
26.0.1 on an Apple M1 Pro, Dec 5, 2026, against the debug server binary and the tests' own proxy, as
test_sender_behind_http_proxy.py runs its cases; the children of a test run side by side. Dummy credentials only."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from connect_proxy import ConnectProxy, environment_without_proxies, refused_port
from test_sender_behind_http_proxy import BINARY, NAME, SOURCE, STEPS, TEST_NET, run_child, server  # noqa: F401
from tensorquill import flight

needs_server = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")

# A bare pyarrow Flight client with no option of the SDK's: what gRPC does on its own with the variables.
RAW = """
import sys, pyarrow.flight as flight
client = flight.FlightClient(sys.argv[1])
try:
    list(client.do_action(flight.Action("x", b""), flight.FlightCallOptions(timeout=float(sys.argv[2]))))
except Exception:
    pass
client.close()
"""


def raw_stderr(endpoint: str, env: dict[str, str], timeout: float = 0.5) -> str:
    done = subprocess.run([sys.executable, "-c", RAW, endpoint, str(timeout)], capture_output=True, text=True,
                          timeout=60, env=environment_without_proxies(SOURCE, **env))
    return done.stderr


def side_by_side(work, items):
    # Four at a time: with several pytest processes at once, twelve children each (72 in all) held the no_proxy runs
    # past their timeouts (seen by a review on an Apple M1 Pro, Dec 5, 2026).
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(work, items))


# Values gRPC's URI parser refuses (True) or takes (False), each run below.
PARSER = {
    "127.0.0.1:3128": True,  # a scheme that starts with a digit: how "host:port" with no scheme reads
    "proxy.example": True,  # no ":", no scheme
    ":3128": True,  # a ":" first, no scheme
    "al_ice:s3cr3t@proxy.example:3128": True,  # "_" in the scheme
    "1http://proxy.example:3128": True,
    "http://proxy.example:3128/?": True,  # an empty query
    "http://proxy.example:3128/?#frag": True,
    "http://proxy.example:3128/?a b": True,  # a blank in the query
    "http://proxy.example:3128/?a^b": True,
    "http://proxy.example:3128/?a[b": True,
    "http://proxy.example:3128/?\N{LATIN SMALL LETTER E WITH ACUTE}": True,  # a character beyond ASCII
    "http://proxy.example:3128/#a#b": True,  # a second "#"
    "http://proxy.example:3128/#a b": True,
    "http://proxy.example:3128/#a|b": True,
    "http://proxy.example:3128/?a=b": False,
    "http://proxy.example:3128/#frag": False,
    "http://proxy.example:3128?x=1#y?z": False,
    "Http://proxy.example:3128/?/?:@": False,
    "http://proxy.example:3128/?a%zz": False,  # "%" is taken whatever follows it
    "http://proxy.example:3128/p a th": False,  # the path is not checked
    "http://al ice:pw@proxy.example:3128": False,  # nor the authority
    "HTTP://proxy.example:3128": False,
    "a+b.c-d://proxy.example:3128": False,  # a scheme gRPC parses and then does not take
    "alice:s3cr3t@proxy.example:3128": False,  # scheme "alice" and no authority: gRPC's line says "Error: OK" only
}


def test_the_values_grpcs_uri_parser_refuses_are_the_ones_the_helper_says():
    """A bare Flight client, the value in https_proxy: gRPC writes "cannot parse value of 'http_proxy' env var. Error:
    INVALID_ARGUMENT: Could not parse '...' from uri '<the whole value>'" exactly for the values _grpc_uri refuses
    (no scheme; a scheme with a character other than letters, digits, '+', '-', '.', or that does not start with a
    letter; an empty query; a query or fragment with a character other than RFC 3986's unreserved and sub-delims, ':',
    '@', '/', '?' and '%'). Its other lines about a proxy value ("Error: OK" for no authority, "'a+b.c-d' scheme not
    supported in proxy URI") hold no more than the scheme."""
    def run(value):
        return value, "from uri '" in raw_stderr(f"grpc://{NAME}:1", {"https_proxy": value})

    measured = dict(side_by_side(run, list(PARSER)))
    assert measured == PARSER
    assert {value: flight._grpc_uri(value) is None for value in PARSER} == PARSER


@pytest.mark.parametrize("variable", ["grpc_proxy", "https_proxy", "http_proxy"])
def test_the_proxy_is_turned_off_for_a_value_grpc_refuses_and_for_nothing_else(variable):
    for value, refused in PARSER.items():
        options = dict(flight._proxy_channel_options(f"grpc://{NAME}:1", {variable: value}))
        assert options == ({"grpc.enable_http_proxy": 0} if refused else {}), value
        assert flight.proxy_named(f"grpc://{NAME}:1", {variable: value}) is None or not refused
    # Only the variable gRPC reads counts: an https_proxy gRPC refuses behind a grpc_proxy it takes turns nothing off.
    env = {"grpc_proxy": "http://proxy.example:3128", "https_proxy": "proxy.example"}
    assert flight._proxy_channel_options(f"grpc://{NAME}:1", env) == []
    assert flight._proxy_channel_options(f"grpc://{NAME}:1", {"grpc_proxy": ""}) == []
    assert dict(flight._proxy_channel_options("grpc://127.0.0.1:1", {})) == {
        "grpc.enable_http_proxy": 0, "grpc.address_http_proxy_enabled_addresses": ""}


@needs_server
@pytest.mark.parametrize("mode", ["send", "heartbeat"])
def test_grpc_writes_no_line_with_the_value_for_the_sender_or_the_heartbeat(tmp_path, server, mode):  # noqa: F811
    """With the proxy turned off for a value gRPC refuses, no line of gRPC's prints any of it, for the sender and
    for the heartbeat; the bare client, given the same value, prints it whole."""
    values = ["al_ice:s3cr3t@127.0.0.1:{port}", "http://alice:s3?cr 3t@127.0.0.1:{port}",
              "http://alice:s3#cr#3t@127.0.0.1:{port}"]

    def run(value):
        value = value.format(port=refused_port())
        _, stderr, _ = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {"https_proxy": value}, mode=mode,
                                 timeout=1.0)
        return stderr, raw_stderr(f"grpc://{NAME}:{server.port}", {"https_proxy": value})

    for stderr, bare in side_by_side(run, values):
        assert "s3" in bare
        assert not any(piece in stderr for piece in ("alice", "al_ice", "s3", "cr3t")), stderr


# no_proxy entries with the bits written in ways absl::SimpleAtoi reads or refuses: True when gRPC was measured to send
# the stream through the proxy (the entry did not match the endpoint 192.0.2.10).
NO_PROXY_BITS = {
    "192.0.2.0/ 24": False,  # blanks around the number are taken
    "192.0.2.0/\t24": False,
    "192.0.2.0/+24": False,  # and a "+"
    "192.0.2.0/024": False,
    "192.0.2.0/24 ": False,
    "192.0.2.0/0": False,  # no bit: every address of the family
    "192.0.2.0/-24": True,
    "192.0.2.0/24x": True,
    "192.0.2.0/4294967320": True,  # beyond uint32_t
    "192.0.2.0 /24": True,  # a blank before the "/": no address
}


@needs_server
def test_no_proxy_bits_are_read_as_grpc_reads_them(tmp_path, server):  # noqa: F811
    def run(entry):
        with ConnectProxy(route_to="127.0.0.1") as proxy:
            env = {"https_proxy": proxy.url(), "no_proxy": entry}
            run_child(tmp_path, f"grpc://{TEST_NET}:{server.port}", env, timeout=1.5)
            through = len(proxy.lines) > 0
        return entry, through, flight.proxy_named(f"grpc://{TEST_NET}:{server.port}", env) is not None

    found = side_by_side(run, list(NO_PROXY_BITS))
    assert {entry: through for entry, through, _ in found} == NO_PROXY_BITS
    assert {entry: named for entry, _, named in found} == NO_PROXY_BITS


@needs_server
@pytest.mark.parametrize("enabled, through", [("192.0.2.0/24", True), ("198.51.100.0/24", False), ("2.10", True),
                                              ("", False)])
def test_the_address_proxy_is_named_when_grpc_sends_the_stream_through_it(tmp_path, server, enabled, through):  # noqa: F811
    """GRPC_ADDRESS_HTTP_PROXY (an address and port) takes a stream whose endpoint's address is in
    GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES, a CIDR block or a suffix of the address as gRPC writes it; no channel
    option of the SDK's keeps it off for an endpoint beyond loopback, and the outage line names it (proxy_named)."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        env = {"GRPC_ADDRESS_HTTP_PROXY": proxy.address, "GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES": enabled}
        found, _, run_id = run_child(tmp_path, f"grpc://{TEST_NET}:{server.port}", env, timeout=2.5)
        assert (len(proxy.lines) > 0) is through, proxy.lines
    assert found["ok"] is through
    assert flight.proxy_named(f"grpc://{TEST_NET}:{server.port}", env) == ("GRPC_ADDRESS_HTTP_PROXY" if through
                                                                          else None)


@needs_server
def test_the_outage_line_names_the_address_proxy_that_failed(tmp_path, server):  # noqa: F811
    """Through a GRPC_ADDRESS_HTTP_PROXY that answers 403, the sender's line names that variable, and nothing of the
    other variables' kind is said."""
    with ConnectProxy(refuse=403) as proxy:
        env = {"GRPC_ADDRESS_HTTP_PROXY": proxy.address, "GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES": "192.0.2.0/24"}
        found, stderr, _ = run_child(tmp_path, f"grpc://{TEST_NET}:{server.port}", env, timeout=1.5)
        assert len(proxy.lines) >= 1
    assert "response code 403" in found["error"]
    lines = [line for line in stderr.splitlines() if "tensorquill:" in line and "proxy" in line.lower()]
    assert lines and all("HTTP proxy named by GRPC_ADDRESS_HTTP_PROXY" in line for line in lines), lines


def test_the_line_says_a_named_endpoint_may_go_through_the_address_proxy(monkeypatch):
    """The words the sender adds to its outage line for an endpoint named by a host name with both address variables
    set: it may go through GRPC_ADDRESS_HTTP_PROXY, which nothing was looked up to tell."""
    from types import SimpleNamespace

    for name in ("https_proxy", "http_proxy", "grpc_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GRPC_ADDRESS_HTTP_PROXY", "127.0.0.1:3128")
    monkeypatch.setenv("GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES", "10.0.0.0/8")
    said = flight.FlightSender._through_proxy(SimpleNamespace(endpoint="grpc://svc.example:443"))
    assert said.startswith(" gRPC may send this stream through the HTTP proxy named by GRPC_ADDRESS_HTTP_PROXY"), said
    monkeypatch.delenv("GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES")
    assert flight.FlightSender._through_proxy(SimpleNamespace(endpoint="grpc://svc.example:443")) == ""


def test_a_named_endpoint_is_never_looked_up_for_the_address_proxy(monkeypatch):
    """For an endpoint written as a name, nothing is looked up (a lookup on the caller's thread held close(0.3) for
    5.35 s with a resolver that answered in 5 s, a review measured on Dec 5, 2026): proxy_named names no address proxy
    for it, and the line says the stream may go through GRPC_ADDRESS_HTTP_PROXY when both variables are set."""
    import socket

    def lookup(*args, **named):
        raise AssertionError("looked up")

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    env = {"GRPC_ADDRESS_HTTP_PROXY": "127.0.0.1:3128", "GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES": "192.0.2.0/24"}
    assert flight.proxy_named("grpc://svc.example:443", env) is None
    assert flight._address_proxy_may_take("grpc://svc.example:443", env) is True
    assert flight._address_proxy_may_take("grpc://192.0.2.10:443", env) is False  # an address: proxy_named decides
    assert flight._address_proxy_may_take("grpc://localhost:443", env) is False
    assert flight._address_proxy_may_take("grpc://svc.example:443", {"GRPC_ADDRESS_HTTP_PROXY": "127.0.0.1:3128"}) \
        is False
    assert flight._address_proxy_may_take("grpc://svc.example:443", {**env, "GRPC_ADDRESS_HTTP_PROXY": "proxy:1"}) \
        is False


@needs_server
@pytest.mark.parametrize("host", ["127.0.0.1", TEST_NET])
def test_an_address_proxy_that_is_not_an_address_is_not_printed_by_grpc(tmp_path, server, host):  # noqa: F811
    """gRPC writes "cannot parse value of 'GRPC_ADDRESS_HTTP_PROXY' env var ... Failed to parse address:<the whole
    value>" for each address it connects to, whatever grpc.enable_http_proxy says; the SDK gives such a value's
    channel a placeholder address with no address to send through it, which changes no route, and the line is gone.
    The loopback endpoint's rows all arrive."""
    env = {"GRPC_ADDRESS_HTTP_PROXY": "http://alice:s3cr3t@127.0.0.1:3128",
           "GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES": "0.0.0.0/0"}
    assert "s3cr3t" in raw_stderr(f"grpc://{host}:{server.port}", env)
    found, stderr, run_id = run_child(tmp_path, f"grpc://{host}:{server.port}", env, timeout=1.5 if host == TEST_NET
                                      else 3.0)
    assert "alice" not in stderr and "s3cr3t" not in stderr, stderr
    if host == "127.0.0.1":
        assert found["ok"] is True and server.steps(run_id) == list(range(STEPS))
    assert flight.proxy_named(f"grpc://{host}:{server.port}", env) is None


@pytest.mark.parametrize("text, taken", [("127.0.0.1:3128", True), ("[::1]:3128", True), ("[fe80::1%lo0]:1", True),
                                         ("127.0.0.1", False), ("127.0.0.1:", False), ("127.0.0.1:65536", False),
                                         ("127.0.0.1: 80", True), ("127.0.0.1:80x", True), ("::1:80", False),
                                         ("proxy.example:3128", False), ("http://127.0.0.1:3128", False)])
def test_what_grpc_takes_for_an_address_proxy(text, taken):
    assert flight._socket_address(text) is taken


@needs_server
def test_a_trace_that_would_print_the_proxy_password_is_said_once(tmp_path, server):  # noqa: F811
    """GRPC_TRACE=all makes gRPC print each channel's settings, among them "grpc.http_connect_headers=Proxy-Authorization:
    Basic <base64 of user:password>" (measured; GRPC_VERBOSITY=debug alone prints nothing of it). The SDK cannot keep
    it out of gRPC's standard error and says so once, naming the variable only; with no user in the URL, or no
    GRPC_TRACE, it says nothing."""
    proxy = f"http://alice:s3cr3t@127.0.0.1:{refused_port()}"
    _, traced, _ = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {"https_proxy": proxy, "GRPC_TRACE": "all"},
                             mode="pair", timeout=1.0)
    said = [line for line in traced.splitlines() if "GRPC_TRACE is set" in line]
    assert len(said) == 1 and "https_proxy" in said[0] and "s3cr3t" not in said[0], said
    for env in ({"https_proxy": proxy}, {"https_proxy": proxy, "GRPC_VERBOSITY": "debug"},
                {"https_proxy": f"http://127.0.0.1:{refused_port()}", "GRPC_TRACE": "all"}):
        _, stderr, _ = run_child(tmp_path, f"grpc://{NAME}:{server.port}", env, timeout=1.0)
        assert "GRPC_TRACE is set" not in stderr
        assert "s3cr3t" not in stderr and "YWxpY2U6czNjcjN0" not in stderr


def test_which_proxy_carries_credentials_into_grpcs_settings():
    assert flight._proxy_with_credentials(f"grpc://{NAME}:1", {"https_proxy": "http://alice:pw@proxy.example:1"}) \
        == "https_proxy"
    assert flight._proxy_with_credentials(f"grpc://{NAME}:1", {"https_proxy": "http://alice@proxy.example:1"}) \
        == "https_proxy"
    # An "@" after the authority: gRPC still sets the header from what stands before the authority's last "@".
    assert flight._proxy_with_credentials(f"grpc://{NAME}:1", {"https_proxy": "http://alice:s3@cr/3t@proxy:1"}) \
        == "https_proxy"
    for env in ({"https_proxy": "http://proxy.example:1"}, {"https_proxy": "http://alice:pw@proxy.example:1",
                                                            "no_proxy": NAME},
                {"https_proxy": "al_ice:pw@proxy.example:1"}, {"HTTPS_PROXY": "http://alice:pw@proxy.example:1"}):
        assert flight._proxy_with_credentials(f"grpc://{NAME}:1", env) is None
    assert flight._proxy_with_credentials("grpc://127.0.0.1:1", {"https_proxy": "http://alice:pw@proxy:1"}) is None
