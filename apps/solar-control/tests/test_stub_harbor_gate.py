"""Unit tests for the stub Harbor's gated blob-pull test helper."""

from __future__ import annotations

import http.client
import threading
from urllib.parse import urlparse

import pytest

from tests_integration.fixtures import stub_harbor
from tests_integration.fixtures.stub_harbor import StubHarbor, sha256_digest


def _start_gated_stub() -> tuple[StubHarbor, str, str]:
    stub = StubHarbor()
    base_url = stub.start()
    repo = "supernova/gated-model"
    payload = b"gated-model-bytes"
    host = base_url.removeprefix("http://")
    stub.register_model(f"{host}/{repo}:v1", {"model.bin": payload})
    url = f"{base_url}/v2/{repo}/blobs/{sha256_digest(payload)}"
    return stub, repo, url


def _start_blob_request(url: str) -> tuple[threading.Thread, dict[str, object]]:
    result: dict[str, object] = {}

    def fetch() -> None:
        parsed = urlparse(url)
        assert parsed.hostname is not None and parsed.port is not None
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10.0)
        try:
            conn.request(
                "GET",
                parsed.path,
                headers={"Authorization": f"Bearer {stub_harbor._TOKEN}"},
            )
            response = conn.getresponse()
            result["status"] = response.status
            result["body"] = response.read()
        except Exception as exc:  # noqa: BLE001
            result["error"] = exc
        finally:
            conn.close()

    thread = threading.Thread(target=fetch, daemon=True)
    thread.start()
    return thread, result


def test_gate_blob_pulls_releases_request_when_body_raises() -> None:
    stub, repo, url = _start_gated_stub()
    try:
        with (
            pytest.raises(RuntimeError, match="boom"),
            stub.gate_blob_pulls(repo) as gate,
        ):
            thread, result = _start_blob_request(url)
            assert gate.entered.wait(5.0)
            assert gate.waiters == 1
            raise RuntimeError("boom")

        thread.join(5.0)
        assert not thread.is_alive()
        assert "error" not in result, result
        assert result == {"status": 200, "body": b"gated-model-bytes"}
        assert gate.release.is_set()
        assert gate.waiters == 0
    finally:
        stub.stop()


def test_stub_stop_releases_parked_blob_request() -> None:
    stub, repo, url = _start_gated_stub()
    try:
        with stub.gate_blob_pulls(repo) as gate:
            thread, result = _start_blob_request(url)
            assert gate.entered.wait(5.0)
            assert gate.waiters == 1

            stub.stop()
            thread.join(5.0)
            assert not thread.is_alive()
            assert "error" not in result, result
            assert result == {"status": 200, "body": b"gated-model-bytes"}
            assert gate.release.is_set()
            assert gate.waiters == 0
    finally:
        stub.stop()


def test_reset_releases_parked_blob_request() -> None:
    stub, repo, url = _start_gated_stub()
    try:
        with stub.gate_blob_pulls(repo) as gate:
            thread, result = _start_blob_request(url)
            assert gate.entered.wait(5.0)
            assert gate.waiters == 1

            stub.reset()
            thread.join(5.0)
            assert not thread.is_alive()
            assert "error" not in result, result
            assert result == {"status": 200, "body": b"gated-model-bytes"}
            assert gate.release.is_set()
            assert gate.waiters == 0
            assert stub.state.get_blob_gate(repo) is None
            assert stub.received_requests() == []
    finally:
        stub.stop()
