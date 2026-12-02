"""A token sent over `grpc://` to a host beyond loopback is said once (Dec 2, 2026), through the package's usual
warning (a RuntimeWarning, logged instead under `python -W error`): anyone on the network path can read it. Loopback
is read from the address as written, never by a lookup; nothing is refused and nothing raises. The sender and the
heartbeat both say it, once per endpoint."""

import subprocess
import sys
import warnings

import pytest

from tensorquill import flight


@pytest.fixture(autouse=True)
def _fresh():
    flight._SAID_CLEARTEXT.clear()
    yield
    flight._SAID_CLEARTEXT.clear()


def _said(call) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if "in cleartext" in str(w.message)]


@pytest.mark.parametrize("location", ["grpc://192.0.2.7:50051", "grpc://trainer-3.example:50051", "grpc://[fe80::1]:50051"])
def test_a_token_to_a_host_beyond_loopback_is_said_once(location):
    said = _said(lambda: [flight._say_cleartext_token(location, "s3cret") for _ in range(2)])
    assert len(said) == 1, said
    assert location in said[0] and "grpcs://" in said[0] and "s3cret" not in said[0]


@pytest.mark.parametrize(("location", "token"), [
    ("grpc://127.0.0.1:50051", "t"), ("grpc://127.3.4.5:50051", "t"), ("grpc://localhost:50051", "t"),
    ("grpc://[::1]:50051", "t"), ("grpc+tls://192.0.2.7:50051", "t"), ("grpc://192.0.2.7:50051", None),
    ("grpc://192.0.2.7:50051", ""),
])
def test_loopback_tls_or_no_token_says_nothing(location, token):
    assert _said(lambda: flight._say_cleartext_token(location, token)) == []


def test_under_w_error_it_is_logged_and_nothing_raises():
    code = ("from tensorquill import flight\n"
            "flight._say_cleartext_token('grpc://192.0.2.7:1', 'x')\n"
            "flight._say_cleartext_token('grpc://192.0.2.7:1', 'x')\n")
    # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which `-W error` would turn
    # into an import error before the code under test runs: that one warning is let through.
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", code],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stderr.count("in cleartext") == 1, done.stderr


def test_the_sender_and_the_heartbeat_say_it_once_for_their_endpoint(tmp_path):
    pytest.importorskip("pyarrow")
    records = tmp_path / "r.rank0.jsonl"
    records.write_text("")
    made = []

    def make():
        made.append(flight.Heartbeat("grpc://192.0.2.7:50051", "r", 0, token="t", interval=60))
        made.append(flight.Heartbeat("grpc://192.0.2.9:50051", "r", 0, token=None, interval=60))
        made.append(flight.FlightSender(records, "grpc://192.0.2.7:50051", "r", 0, token="t"))

    try:
        said = _said(make)
    finally:
        for one in made:
            one.close(**({"timeout": 0} if isinstance(one, flight.FlightSender) else {}))
    assert len(said) == 1, said
