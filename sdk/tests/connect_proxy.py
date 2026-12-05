"""A small HTTP proxy for the tests of what the SDK does behind an HTTP proxy (test_sender_behind_http_proxy*.py).

Standard library only. It listens on loopback and takes, on each connection, one request:

- 'CONNECT host:port': answered '200 Connection established' and tunnelled both ways (what gRPC's C core sends for
  any channel it proxies, cleartext or TLS, and what urllib sends for an https:// URL);
- an absolute-form request ('POST http://host:port/path HTTP/1.1', what urllib sends for an http:// URL through a
  proxy): sent on to the origin in origin form with 'Connection: close', and the answer relayed back.

It keeps every request line and header it saw ('requests') and the bytes the client sent into each tunnel or
request ('client_bytes', the first MiB), and can be told to refuse every request ('refuse=403' or any status), to
demand 'Proxy-Authorization' ('credentials="user:pass"', answered 407 when it is missing or wrong), or to close a
tunnel once neither side has sent a byte for 'idle_close' seconds. With 'route_to' set, every request is connected
to that host instead of the one it names (its port kept), so a test can name a host that does not resolve, which
only a proxied client can reach. 'stop()' closes the listener and every connection
and joins every thread; the class is a context manager that stops it on exit.

'refused_port()' gives a loopback port that nothing listens on: bound and closed again at once, so a connection to it
is refused at once. (A port bound and never listened on is not that on macOS: a connection to it gets no answer and
waits for its timeout, seen on an Apple M1 Pro, Dec 2026.)
"""

from __future__ import annotations

import base64
import os
import select
import socket
import threading
import time
import urllib.parse

MAX_HEADER = 64 * 1024
KEEP_BYTES = 1024 * 1024


class ConnectProxy:
    def __init__(self, *, refuse: int | None = None, credentials: str | None = None,
                 idle_close: float | None = None, route_to: str | None = None) -> None:
        self.refuse = refuse
        self.route_to = route_to
        self.credentials = credentials
        self.idle_close = idle_close
        self.requests: list[dict] = []
        self.client_bytes = bytearray()
        self.closed_idle = 0  # tunnels this proxy closed for silence
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._sockets: set[socket.socket] = set()
        self._threads: list[threading.Thread] = []
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(64)
        self._listener.settimeout(0.1)
        self.port = self._listener.getsockname()[1]
        self.address = f"127.0.0.1:{self.port}"
        self._accepter = threading.Thread(target=self._accept, name="test-connect-proxy", daemon=True)
        self._accepter.start()

    def url(self, userinfo: str | None = None) -> str:
        return f"http://{userinfo + '@' if userinfo else ''}{self.address}"

    @property
    def lines(self) -> list[str]:
        with self._lock:
            return [request["line"] for request in self.requests]

    def __enter__(self) -> "ConnectProxy":
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def stop(self) -> None:
        self._stopped.set()
        self._accepter.join(5)
        self._listener.close()
        with self._lock:
            sockets = list(self._sockets)
            threads = list(self._threads)
        for sock in sockets:
            _close(sock)
        for thread in threads:
            thread.join(5)

    # --- inside ----------------------------------------------------------------------------------------------------

    def _accept(self) -> None:
        while not self._stopped.is_set():
            try:
                client, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            client.settimeout(None)
            thread = threading.Thread(target=self._serve, args=(client,), name="test-connect-proxy-conn", daemon=True)
            with self._lock:
                self._sockets.add(client)
                self._threads.append(thread)
            thread.start()

    def _keep(self, data: bytes) -> None:
        with self._lock:
            room = KEEP_BYTES - len(self.client_bytes)
            if room > 0:
                self.client_bytes += data[:room]

    def _serve(self, client: socket.socket) -> None:
        upstream = None
        try:
            head = b""
            while b"\r\n\r\n" not in head and len(head) < MAX_HEADER:
                chunk = client.recv(4096)
                if not chunk:
                    return
                head += chunk
            header, _, rest = head.partition(b"\r\n\r\n")
            text = header.decode("latin-1").split("\r\n")
            line, fields = text[0], {}
            for field in text[1:]:
                name, _, value = field.partition(":")
                fields[name.strip().lower()] = value.strip()
            with self._lock:
                self.requests.append({"line": line, "headers": fields})
            if self.refuse is not None:
                client.sendall(f"HTTP/1.1 {self.refuse} Refused by the test proxy\r\nContent-Length: 0\r\n"
                               "Connection: close\r\n\r\n".encode())
                return
            if self.credentials is not None:
                wanted = "Basic " + base64.b64encode(self.credentials.encode()).decode()
                if fields.get("proxy-authorization") != wanted:
                    client.sendall(b"HTTP/1.1 407 Proxy Authentication Required\r\n"
                                   b"Proxy-Authenticate: Basic realm=\"test\"\r\nContent-Length: 0\r\n"
                                   b"Connection: close\r\n\r\n")
                    return
            method, target, version = (line.split(" ") + ["", "", ""])[:3]
            if method == "CONNECT":
                host, _, port = target.rpartition(":")
                upstream = self._open(host.strip("[]"), int(port))
                if upstream is None:
                    client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    return
                client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                if rest:
                    self._keep(rest)
                    upstream.sendall(rest)
            else:
                parts = urllib.parse.urlsplit(target)
                upstream = self._open(parts.hostname or "", parts.port or 80)
                if upstream is None:
                    client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    return
                path = parts.path or "/"
                if parts.query:
                    path += "?" + parts.query
                kept = [field for field in text[1:] if field.split(":", 1)[0].strip().lower()
                        not in ("connection", "proxy-connection", "proxy-authorization", "keep-alive")]
                forwarded = "\r\n".join([f"{method} {path} {version}", *kept, "Connection: close"]).encode("latin-1")
                upstream.sendall(forwarded + b"\r\n\r\n" + rest)
                self._keep(rest)
            self._pump(client, upstream)
        except OSError:
            pass
        finally:
            for sock in (client, upstream):
                if sock is not None:
                    _close(sock)
                    with self._lock:
                        self._sockets.discard(sock)

    def _open(self, host: str, port: int) -> socket.socket | None:
        if self.route_to is not None:
            host = self.route_to
        try:
            upstream = socket.create_connection((host, port), timeout=5)
        except OSError:
            return None
        upstream.settimeout(None)
        with self._lock:
            self._sockets.add(upstream)
        return upstream

    def _pump(self, client: socket.socket, upstream: socket.socket) -> None:
        last = time.monotonic()
        while not self._stopped.is_set():
            readable, _, _ = select.select([client, upstream], [], [], 0.1)
            if not readable:
                if self.idle_close is not None and time.monotonic() - last >= self.idle_close:
                    with self._lock:
                        self.closed_idle += 1
                    return
                continue
            last = time.monotonic()
            for sock in readable:
                data = sock.recv(65536)
                if not data:
                    return
                if sock is client:
                    self._keep(data)
                    upstream.sendall(data)
                else:
                    client.sendall(data)


def _close(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


# Every variable that can send a connection of the SDK through a proxy or keep it from one: gRPC's C core reads the
# lower-case names, grpc_proxy and no_grpc_proxy, and the GRPC_ADDRESS_HTTP_PROXY pair; urllib reads any *_proxy in
# either case. Matched without regard to case, so a test's child starts with none of them, whatever the machine has.
PROXY_VARIABLES = frozenset({
    "http_proxy", "https_proxy", "all_proxy", "no_proxy", "grpc_proxy", "no_grpc_proxy",
    "grpc_address_http_proxy", "grpc_address_http_proxy_enabled_addresses",
})
# The SDK's own variables that would change what a child sends or where.
SDK_VARIABLES = frozenset({"tensorquill_token", "tensorquill_endpoint", "tensorquill_tls_ca", "tensorquill_judge_token"})


def environment_without_proxies(source_folder: str | None = None, **extra: str) -> dict[str, str]:
    """This process's environment without any proxy variable or SDK variable (in either case), with 'extra' added,
    and 'source_folder' first on PYTHONPATH so a child imports the package under test."""
    env = {name: value for name, value in os.environ.items()
           if name.lower() not in PROXY_VARIABLES and name.lower() not in SDK_VARIABLES}
    if source_folder is not None:
        env["PYTHONPATH"] = os.pathsep.join([source_folder, *filter(None, [env.get("PYTHONPATH")])])
    env.update(extra)
    return env


def refused_port() -> int:
    """A loopback port nothing listens on, a moment ago free: a connection to it is refused at once, unless another
    process takes the port in between."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()
