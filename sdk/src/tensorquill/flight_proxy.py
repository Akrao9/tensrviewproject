"""The proxy gate: which proxy gRPC would send a stream through (`proxy_named`, `_proxy_channel_options`,
`_address_proxy_may_take`), the proxy values the sender refuses before it connects (`_grpc_proxy_unusable`,
`_urllib_proxy_unusable`, `proxy_unusable_words`, said once by `_say_proxy_unusable`), and a proxy variable that
holds credentials (`_proxy_with_credentials`, `_say_trace_with_proxy_credentials`). The rules follow gRPC's and
urllib's own reading of those variables, as each comment says where. Moved out of `flight.py`, which still exports
every name defined here.

Imports `flight_endpoint` and no other module of the sender; no optional package.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Mapping, NamedTuple

from .manifest import _say
from .flight_endpoint import _host_and_port, _ipv4, _is_loopback


# What gRPC's URI parser takes (src/core/util/uri.cc at grpc v1.81.1, the gRPC pyarrow 26.0.1 carries): a scheme of
# letters, digits, "+", "-" and "." that starts with a letter; a query or fragment of RFC 3986's unreserved and
# sub-delims characters, ":", "@", "/", "?" and "%".
_SCHEME_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-.")
_QUERY_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~!$&'()*+,;=:@/?%")
# What absl::StripAsciiWhitespace and absl::SimpleAtoi take for blanks.
_ASCII_BLANKS = " \t\n\v\f\r"

PROXY_VARIABLES = ("grpc_proxy", "https_proxy", "http_proxy")
# gRPC's address proxy (`HttpProxyMapper::MapAddress`): an address and port, used for an endpoint whose resolved
# address is in the second variable's list; both read in upper case only.
ADDRESS_PROXY_VARIABLE = "GRPC_ADDRESS_HTTP_PROXY"
ADDRESS_PROXY_ENABLED_VARIABLE = "GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES"


class _ProxyValue(NamedTuple):
    """A proxy URL as gRPC's `URI::Parse` reads it (`_grpc_uri`): its scheme, lower-cased; the authority as written,
    from after "//" to the first "/", "?" or "#" (None without "//"); and the text after the authority."""
    scheme: str
    authority: str | None
    after: str


def _grpc_uri(text: str) -> _ProxyValue | None:
    """`text` as gRPC 1.81.1's `URI::Parse` reads it, or None when that parser refuses it, which is when gRPC writes
    "cannot parse value of 'http_proxy' env var ... from uri '<the whole value>'" to standard error for each
    connection: no ":" or one at the start (no scheme); a scheme with a character other than letters, digits, "+",
    "-" and ".", or that does not start with a letter; a "?" followed by nothing before the end or a "#" (an empty
    query); a query or a fragment with a character outside `_QUERY_CHARS` (a blank, "^", a second "#"). The authority
    and the path are not checked. Each rule is held by a run against gRPC (`tests/test_proxy_values_grpc_refuses.py`)."""
    colon = text.find(":")
    if colon <= 0:
        return None
    scheme = text[:colon]
    if any(c not in _SCHEME_CHARS for c in scheme) or not ("A" <= scheme[0] <= "Z" or "a" <= scheme[0] <= "z"):
        return None
    remaining = text[colon + 1:]
    authority = None
    if remaining.startswith("//"):
        remaining = remaining[2:]
        end = min([i for i in (remaining.find(c) for c in "/?#") if i >= 0] or [len(remaining)])
        authority, remaining = remaining[:end], remaining[end:]
    after = remaining
    end = min([i for i in (remaining.find(c) for c in "?#") if i >= 0] or [len(remaining)])
    remaining = remaining[end:]  # past the path, which is not checked
    if remaining.startswith("?"):
        query = remaining[1:].partition("#")[0]
        if not query or any(c not in _QUERY_CHARS for c in query):
            return None
        remaining = remaining[1 + len(query):]
    if remaining.startswith("#") and any(c not in _QUERY_CHARS for c in remaining[1:]):
        return None
    return _ProxyValue(scheme.lower(), authority, after)


def _percent_decoded(text: str) -> str:
    """`text` with each "%" and two hex digits decoded and the rest as it is, as gRPC's `URI::PercentDecode` does."""
    from urllib.parse import unquote

    return unquote(text, errors="replace")


def _grpc_proxy_variable(environ: Mapping[str, str]) -> str | None:
    """The proxy variable gRPC reads (`GetHttpProxyServer`): the first of `grpc_proxy`, `https_proxy`, `http_proxy`
    that is set, in lower case only, even when empty (an empty one means no proxy)."""
    return next((name for name in PROXY_VARIABLES if name in environ), None)


def _grpc_refuses_proxy(environ: Mapping[str, str]) -> bool:
    """Whether the proxy variable gRPC reads holds a value its URI parser refuses (`_grpc_uri`)."""
    variable = _grpc_proxy_variable(environ)
    return variable is not None and environ[variable] != "" and _grpc_uri(environ[variable]) is None


# A plain host and port, the only proxy host the SDK sends through when a proxy variable holds a user part: a DNS name
# of letters, digits, hyphens and dots (an IPv4 address among them), or an IPv6 address in brackets, and an optional
# ":" and port of digits.
_PLAIN_HOST = re.compile(r"(?:[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.?|\[[0-9A-Fa-f:.]+\])(?::[0-9]+)?")


def _plain_host(text: str) -> bool:
    """Whether `text` is a plain host and port (`_PLAIN_HOST`)."""
    return _PLAIN_HOST.fullmatch(text) is not None


def _decoded_twice(text: str) -> str:
    """`text` percent-decoded twice, as gRPC decodes the host it takes from a proxy variable: once parsing the
    variable (`URI::Parse`), again parsing that host as the channel's target (`ResolverRegistry`)."""
    return _percent_decoded(_percent_decoded(text))


def _grpc_proxy_unusable(location: str, environ: Mapping[str, str] | None = None) -> str | None:
    """The name of the proxy variable gRPC would send a channel to `location` through when the SDK refuses to use it,
    else None. The SDK then opens no channel (`ProxyUnusable`): with a host that is not a plain host:port gRPC can
    take part of the user and password for the proxy's host and print it, in its errors ("errors resolving
    alice:s3"), in a line of its own ("Error parsing URI(s). '...'") and in its trace, and no such value reached a
    proxy (`tests/test_proxy_gate.py` holds both against gRPC 1.81.1, pyarrow 26.0.1, Dec 5, 2026).

    Only when gRPC would use the variable: not for a loopback endpoint, an empty variable, a value gRPC's URI parser
    refuses (`_grpc_uri`; the channel turns the proxy off, `_proxy_channel_options`), a scheme other than `http`, no
    authority, or a host `no_grpc_proxy` or `no_proxy` keeps off; and only when the value, percent-decoded twice,
    holds an "@" (a user part, or a percent-encoded "@" gRPC decodes into its host). Refused then: an "@" after the
    authority as gRPC ends it (at the first "/", "?" or "#"), which a password with such a character not encoded
    makes and a proxy URL with an "@" in its path cannot be told from; or a host, after the authority's last "@",
    that is not a plain host:port as written (a plain one holds no "%", so it is the same decoded once or twice, as
    gRPC decodes it). Never raises."""
    try:
        env = os.environ if environ is None else environ
        host = _host_and_port(location)[0]
        variable = _grpc_proxy_variable(env)
        if not host or _is_loopback(host) or variable is None or not env[variable]:
            return None
        value = env[variable]
        parsed = _grpc_uri(value)
        if parsed is None or parsed.scheme != "http" or not parsed.authority or "@" not in _decoded_twice(value):
            return None
        name = host.lower().strip("[]")
        listed = env["no_grpc_proxy"] if "no_grpc_proxy" in env else env.get("no_proxy")
        if listed is not None and _address_included(_as_address(name), name, listed):
            return None
        where = parsed.authority.rpartition("@")[2]
        if "@" in parsed.after or not _plain_host(where):  # plain has no "%": decoding it once or twice changes nothing
            return variable
        return None
    except Exception:  # noqa: BLE001  a value that cannot be read is refused by gRPC's own rules
        return None


def _urllib_proxy_unusable(value: str) -> bool:
    """Whether the trigger refuses an http or https proxy URL urllib would use (`trigger.Trigger`): when urllib cannot
    read it (`urllib.request._parse_proxy` raises "proxy URL with no authority: '<the whole value>'", and urllib
    posts nothing then either); or when `value`, percent-decoded twice, holds an "@" and the host urllib takes,
    percent-decoded as `ProxyHandler` decodes it, is not a plain host:port (`_plain_host`; http.client then says
    "nonnumeric port: '<part of the password>'"). urllib ends the authority at the first "/" after the first "@", so
    a raw "/", "?" or "#" in a password is no refusal here. Never raises."""
    try:
        from urllib.request import _parse_proxy  # type: ignore[attr-defined]

        try:
            hostport = _parse_proxy(value)[3]
        except Exception:  # noqa: BLE001  urllib would raise with the whole value in its text, and post nothing
            return True
        if "@" not in _decoded_twice(value):
            return False
        return not hostport or not _plain_host(_percent_decoded(hostport))
    except Exception:  # noqa: BLE001
        return True


def proxy_unusable_words(variable: str) -> str:
    """The SDK's sentence for a proxy variable it refuses: its name only, never any part of its value."""
    return (f"{variable} does not name a proxy as host:port (after any user and password), so nothing is sent; "
            "correct the variable or unset it")


_SAID_UNUSABLE: set[str] = set()


def _say_proxy_unusable(variable: str) -> None:
    """Says once per process and variable, on stderr, that nothing is sent (the sender and the heartbeat both meet it).
    Never raises."""
    try:
        if variable in _SAID_UNUSABLE:
            return
        _SAID_UNUSABLE.add(variable)
        print(f"tensorquill: {proxy_unusable_words(variable)} (no stream and no heartbeat). The local records file "
              "keeps every line, and python -m tensorquill send sends it once the variable is right. Training "
              "continues; said once.", file=sys.stderr)
    except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
        pass


def _socket_address(text: str) -> bool:
    """Whether `text` is an address and port as gRPC's `StringToSockaddr` takes one ("a.b.c.d:port", "[v6]:port", a
    port of 0 to 65535 as sscanf's "%d" reads it): what `GRPC_ADDRESS_HTTP_PROXY` must hold, else gRPC writes its
    whole value to standard error ("cannot parse value of 'GRPC_ADDRESS_HTTP_PROXY' env var ... Failed to parse
    address:<the value>") for each address it connects to, whatever `grpc.enable_http_proxy` says (seen on Dec 5,
    2026 with pyarrow 26.0.1)."""
    import ipaddress

    if text.startswith("["):
        host, close, rest = text[1:].partition("]")
        if not close or not rest.startswith(":") or ":" not in host:
            return False
        port = rest[1:]
        try:
            ipaddress.IPv6Address(host.split("%", 1)[0])
        except ValueError:
            return False
    else:
        if text.count(":") != 1:
            return False
        host, _, port = text.partition(":")
        if _ipv4(host) is None:
            return False
    found = re.match(r"([+-]?)([0-9]+)", port.lstrip(_ASCII_BLANKS))
    return found is not None and 0 <= int(found.group(2)) * (-1 if found.group(1) == "-" else 1) <= 65535


def _proxy_channel_options(location: str, environ: Mapping[str, str] | None = None) -> list[tuple[str, Any]]:
    """gRPC's channel options that keep a channel to `location` off a proxy, or keep a proxy variable's value out of
    gRPC's own lines on standard error; every Flight client the SDK opens (the sender's, which the `send` command
    uses too, and the heartbeat's) is given them.

    - For a host that is loopback as written (`_is_loopback`): `grpc.enable_http_proxy` 0, which turns off
      `grpc_proxy`, `https_proxy` and `http_proxy`, and an empty `grpc.address_http_proxy_enabled_addresses`, which
      turns off `GRPC_ADDRESS_HTTP_PROXY` (gRPC's `MapAddress` does not ask the first). gRPC makes no exception for
      loopback, so without them a stream to a local server, its token among its headers, went through the proxy
      (seen on Dec 4 and Dec 5, 2026, Apple M1 Pro, pyarrow 26.0.1).
    - For any other host, `grpc.enable_http_proxy` 0 when the variable gRPC reads holds a value its URI parser
      refuses (`_grpc_uri`): gRPC goes direct for such a value anyway, and would write the whole value, a user and
      password among it, to standard error for each connection.
    - When `GRPC_ADDRESS_HTTP_PROXY` is set to something that is not an address and port (`_socket_address`), a
      placeholder address for `grpc.address_http_proxy` with an empty list of addresses to send through it: gRPC
      uses no address proxy for such a value anyway, and would write it whole to standard error.

    A location that cannot be read gets none. Never raises."""
    try:
        env = os.environ if environ is None else environ
        try:
            host = _host_and_port(location)[0]
        except Exception:  # noqa: BLE001  a location that cannot be read: the channel is made as before
            return []
        options: dict[str, Any] = {}
        if _is_loopback(host):
            options["grpc.enable_http_proxy"] = 0
            options["grpc.address_http_proxy_enabled_addresses"] = ""
        elif _grpc_refuses_proxy(env):
            options["grpc.enable_http_proxy"] = 0
        address = env.get(ADDRESS_PROXY_VARIABLE)
        if address is not None and not _socket_address(address):
            options["grpc.address_http_proxy"] = "0.0.0.0:0"
            options["grpc.address_http_proxy_enabled_addresses"] = ""
        return list(options.items())
    except Exception:  # noqa: BLE001
        return []


def _simple_atoi(text: str) -> int | None:
    """`text` as absl's `SimpleAtoi` reads a uint32_t: blanks around it, an optional "+", decimal digits, at most
    4294967295; else None."""
    text = text.strip(_ASCII_BLANKS)
    if text.startswith("+"):
        text = text[1:]
    if not text or not all("0" <= c <= "9" for c in text):
        return None
    value = int(text)
    return value if value <= 0xFFFFFFFF else None


def _as_address(text: str) -> Any:
    """`text` as an `ipaddress` address when it is written as one, else None."""
    import ipaddress

    try:
        return ipaddress.ip_address(text)
    except ValueError:
        return None


def _address_included(address: Any, host: str, listed: str) -> bool:
    """gRPC's `AddressIncluded`: whether `host` (an endpoint's host as written, or an address as gRPC writes it) or
    `address` (an `ipaddress` address, or None) is in the comma-separated `listed`. Each piece that is not empty is
    stripped of blanks and matches as a suffix of `host` without regard to case (so a piece of blanks matches every
    host), or as a CIDR block "address/bits" against `address`, the bits as `_simple_atoi` reads them (" 8" and "+8"
    are 8; "-8", "8x" and more than 4294967295 match nothing), more bits than the address has meaning all of them,
    and an address with a blank before the "/" none ("*" is no wildcard)."""
    for piece in listed.split(","):
        if not piece:
            continue
        entry = piece.strip(_ASCII_BLANKS)
        if host.lower().endswith(entry.lower()):
            return True
        block, _, bits_text = entry.partition("/")
        bits = _simple_atoi(bits_text) if block and bits_text else None
        base = _as_address(block) if bits is not None and address is not None else None
        if base is None or base.version != address.version:
            continue
        shift = address.max_prefixlen - min(bits, address.max_prefixlen)
        if int(address) >> shift == int(base) >> shift:
            return True
    return False


def proxy_named(location: str, environ: Mapping[str, str] | None = None) -> str | None:
    """The name of the environment variable whose HTTP proxy gRPC will send a stream to `location` through, or None
    when it goes direct. Only the name: no part of the variable's value is returned or printed, since a proxy URL
    can hold a user and password in any part of it (shown on Dec 5, 2026 with a `/` in a password). It reads the
    environment as gRPC 1.81.1 does (http_proxy_mapper.cc and uri.cc; `tests/test_sender_behind_http_proxy.py`,
    `tests/test_review_proxy_named_against_grpc.py` and `tests/test_proxy_values_grpc_refuses.py` hold each rule by
    a run against a real proxy, pyarrow 26.0.1, Dec 2026):

    - the first of `grpc_proxy`, `https_proxy`, `http_proxy` that is set, in lower case only, an empty one meaning
      no proxy; a value gRPC's URI parser refuses (`_grpc_uri`) names nothing (the sender turns the proxy off for
      it, `_proxy_channel_options`); only an `http` URL with an authority is taken, its scheme in either case, the
      authority ending at the first `/`, `?` or `#` and its host after the authority's last `@`;
    - a URL with an `@` after its authority ended (a `/`, `?` or `#` in the password, not percent-encoded) names
      nothing: gRPC then takes part of the user and password for the proxy's address and never reaches the proxy, and
      the sender refuses such a value before any connection (`_grpc_proxy_unusable`);
    - the exceptions are `no_grpc_proxy` when set, else `no_proxy` (`_address_included`);
    - else, `GRPC_ADDRESS_HTTP_PROXY` when it holds an address and port (`_socket_address`) and an address of the
      endpoint is in `GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES` (`_address_included` on the address as gRPC writes
      it), for an endpoint whose host is written as an address; nothing is looked up for a name, which may go
      through it (`_address_proxy_may_take`), since a lookup could hold `close()` past its timeout;
    - a loopback host is never proxied (`_proxy_channel_options`).

    It only names the variable for a line a person reads: nothing is decided by it, and a location or variable it
    cannot read gives None."""
    try:
        env = os.environ if environ is None else environ
        host, port = _host_and_port(location)
        if not host or _is_loopback(host):
            return None
        name = host.lower().strip("[]")
        mine = _as_address(name)
        variable = _grpc_proxy_variable(env)
        if variable is not None and env[variable]:
            value = _grpc_uri(env[variable])
            if value is not None and value.scheme == "http" and value.authority:
                if "@" in value.after:
                    return None  # gRPC tries a proxy made of the user and password: it reaches no proxy
                listed = env["no_grpc_proxy"] if "no_grpc_proxy" in env else env.get("no_proxy")
                if value.authority.rpartition("@")[2] and (listed is None or not _address_included(mine, name, listed)):
                    return variable
        address = env.get(ADDRESS_PROXY_VARIABLE)
        enabled = env.get(ADDRESS_PROXY_ENABLED_VARIABLE)
        if address is None or enabled is None or not _socket_address(address):
            return None
        if mine is not None and _address_included(mine, mine.compressed, enabled):
            return ADDRESS_PROXY_VARIABLE
        return None
    except Exception:  # noqa: BLE001  it only words a line
        return None


def _address_proxy_may_take(location: str, environ: Mapping[str, str] | None = None) -> bool:
    """Whether `GRPC_ADDRESS_HTTP_PROXY` may take a stream to `location` whose host is a name: both address variables
    are set and the first is an address and port. gRPC matches the list against the addresses the name resolves to,
    which the SDK does not look up (a lookup could hold `close()` past its timeout). Never raises."""
    try:
        env = os.environ if environ is None else environ
        host = _host_and_port(location)[0]
        address = env.get(ADDRESS_PROXY_VARIABLE)
        return (bool(host) and not _is_loopback(host) and _as_address(host.strip("[]")) is None and address is not None
                and env.get(ADDRESS_PROXY_ENABLED_VARIABLE) is not None and _socket_address(address))
    except Exception:  # noqa: BLE001
        return False


_SAID_TRACE: set[str] = set()


def _proxy_with_credentials(location: str, environ: Mapping[str, str] | None = None) -> str | None:
    """The name of the proxy variable gRPC reads when it sends a channel to `location` through that proxy with a
    user and password (gRPC's `MapName` sets the channel's `grpc.http_connect_headers` to "Proxy-Authorization:Basic"
    and their base64), else None. Never raises."""
    try:
        env = os.environ if environ is None else environ
        host = _host_and_port(location)[0]
        variable = _grpc_proxy_variable(env)
        if not host or _is_loopback(host) or variable is None or not env[variable]:
            return None
        value = _grpc_uri(env[variable])
        if value is None or value.scheme != "http" or not value.authority:
            return None
        user, at, where = value.authority.rpartition("@")
        listed = env["no_grpc_proxy"] if "no_grpc_proxy" in env else env.get("no_proxy")
        name = host.lower().strip("[]")
        if not at or not user or not where or (listed is not None and _address_included(_as_address(name), name,
                                                                                         listed)):
            return None
        return variable
    except Exception:  # noqa: BLE001
        return None


def _say_trace_with_proxy_credentials(location: str) -> None:
    """Says once per process (`_say`) that gRPC's trace lines will hold the proxy's user and password, when
    `GRPC_TRACE` is set and a channel to `location` goes through a proxy named with them (`_proxy_with_credentials`):
    gRPC's tracers that print a channel's settings (pick_first, subchannel, handshaker among them) print its
    "grpc.http_connect_headers=Proxy-Authorization:Basic <base64 of user:password>" to standard error, with
    `GRPC_TRACE=all` alone (`GRPC_VERBOSITY=debug` alone printed nothing of it; measured with pyarrow 26.0.1, gRPC
    1.81.1, on an Apple M1 Pro, Dec 5, 2026). The SDK cannot filter gRPC's standard error, and the trace is the
    user's own setting. Never raises."""
    try:
        if not os.environ.get("GRPC_TRACE", "").strip(_ASCII_BLANKS) or _SAID_TRACE:
            return
        variable = _proxy_with_credentials(location)
        if variable is None:
            return
        _SAID_TRACE.add(variable)
        _say(f"tensorquill: GRPC_TRACE is set and the HTTP proxy named by {variable} holds a user and password, so "
             "gRPC's trace lines on standard error hold them: the channel settings they print include its "
             "Proxy-Authorization header, that user and password in base64. Unset GRPC_TRACE to keep them out. "
             "Said once.", stacklevel=3)
    except Exception:  # noqa: BLE001
        pass
