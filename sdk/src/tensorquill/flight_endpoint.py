"""The address of a sender's endpoint: `grpc://` or `grpcs://` as a Flight location (`_location`), its host and
port (`_host_and_port`), and whether that host is this machine (`_is_loopback`). The proxy gate, the serve token,
the sender, the heartbeat and `attach` read it. Moved out of `flight.py`, which still exports every name defined
here.

Imports no other module of the sender (`flight.py` and the `flight_*.py` modules) and nothing else of the package.
"""

from __future__ import annotations

import ipaddress


def _location(endpoint: str) -> str:
    if endpoint.startswith("grpc://"):
        return endpoint
    if endpoint.startswith("grpcs://"):
        return "grpc+tls://" + endpoint[len("grpcs://") :]
    raise ValueError(f"endpoint must be grpc://host:port or grpcs://host:port, got {endpoint!r}")


def _host_and_port(location: str) -> tuple[str, int | None]:
    """The host and port of a `grpc://` or `grpc+tls://` location as written (`[::1]` as `::1`), the port None
    when none is written or it is not a number."""
    rest = location.split("://", 1)[-1].split("/", 1)[0]
    if rest.startswith("["):
        host, _, after = rest[1:].partition("]")
        port_text = after[1:] if after.startswith(":") else ""
    else:
        host, _, port_text = rest.rpartition(":") if ":" in rest else (rest, "", "")
    return host, int(port_text) if port_text.isdigit() else None


def _is_loopback(host: str) -> bool:
    """Whether `host` is loopback as written, decided from its text alone and the same on every Python (the
    `ipaddress` module's answers changed between versions, for an IPv4-mapped address in 3.13): after one pair of
    brackets and one final dot are taken off and the text is lower-cased, the name `localhost`; an IPv4 address of
    127.0.0.0/8 written as four decimal numbers of 0 to 255 with no leading zero; `::1`; or an IPv4-mapped IPv6
    address (`::ffff:a.b.c.d` or `::ffff:7f00:1`) whose IPv4 part is in 127.0.0.0/8. Nothing is looked up: a name
    that merely starts with one (`localhost.example`, `127.0.0.1.example`), one with a user part (`127.0.0.1@evil`)
    or a zone (`::1%lo0`), the unspecified `0.0.0.0` and a name that resolves to loopback are not."""
    text = host.strip().lower() if isinstance(host, str) else ""
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if text.endswith("."):
        text = text[:-1]
    if text == "localhost":
        return True
    four = _ipv4(text)
    if four is not None:
        return four[0] == 127
    if ":" not in text or "%" in text or not all(c in "0123456789abcdef:." for c in text):
        return False
    import ipaddress

    try:
        packed = ipaddress.IPv6Address(text).packed  # parsing only; the decision is made here, from the bytes
    except ValueError:
        return False
    if packed == bytes(15) + b"\x01":
        return True
    return packed[:12] == bytes(10) + b"\xff\xff" and packed[12] == 127


def _ipv4(text: str) -> tuple[int, ...] | None:
    """The four numbers of a dotted IPv4 address written in decimal (0 to 255, no leading zero), else None."""
    try:
        return tuple(ipaddress.IPv4Address(text).packed)
    except ValueError:
        return None
