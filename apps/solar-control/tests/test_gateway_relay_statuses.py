"""Gateway relay of System One runtime contract errors (400/422/501)."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from app.gateway import OpenAIGateway, UpstreamResponse, UpstreamServiceError
from app.models import Host, HostStatus, RegistryEntry

ALIAS = "decision:demo"
RELAY = frozenset({400, 422, 501})


class _Response:
    def __init__(self, status: int, body: bytes, content_type: str):
        self.status = status
        self._body = body
        self.headers = {"Content-Type": content_type}

    async def read(self):
        return self._body

    async def text(self):
        return self._body.decode()

    async def json(self):
        return json.loads(self._body)


class _RequestContext:
    def __init__(self, response: _Response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _Session:
    closed = False

    def __init__(self, responses):
        self._responses = list(responses)
        self.posted: list[dict] = []

    def post(self, url, *args, **kwargs):
        self.posted.append(kwargs)
        return _RequestContext(self._responses.pop(0))


def _entry(**overrides) -> RegistryEntry:
    return RegistryEntry(
        **{
            "host_id": "host-1",
            "instance_id": "inst-1",
            "url": "http://test-host:3602",
            "api_key": "instance-api-key",
            "model_alias": ALIAS,
            "backend_type": "huggingface_decision",
            "served_model_name": ALIAS,
            **overrides,
        }
    )


def _host() -> Host:
    return Host(
        id="host-1",
        name="host-1",
        url="http://test-host:9000",
        api_key="host-key",
        status=HostStatus.ONLINE,
        supported_backends=["huggingface_decision"],
    )


async def _route(session, *, relay_statuses):
    gateway = OpenAIGateway()
    gateway.session = session
    errors: list[str] = []
    health_failed = AsyncMock()

    async def _emit_error(request_id, model, message, *args, **kwargs):
        errors.append(message)

    with (
        patch.object(gateway, "_ensure_session", AsyncMock()),
        patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(
            gateway, "_find_instance_or_retry", AsyncMock(return_value=_entry())
        ),
        patch.object(gateway, "_emit_success", AsyncMock()),
        patch.object(gateway, "_emit_reroute", AsyncMock()),
        patch.object(gateway, "_emit_error", AsyncMock(side_effect=_emit_error)),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=_host())),
        patch("app.gateway.health_store.mark_healthy", AsyncMock()),
        patch("app.gateway.health_store.mark_failed", health_failed),
        patch("app.gateway.routing_store", AsyncMock()),
    ):
        result = await gateway.route_request(
            model=ALIAS,
            endpoint="/v1/systemone",
            data={
                "model": ALIAS,
                "state": "The message is calm.",
                "questions": {
                    "tone": {
                        "type": "noul",
                        "instructions": "Is it calm?",
                    }
                },
            },
            required_endpoint="/v1/systemone",
            relay_statuses=relay_statuses,
        )
    return result, errors, health_failed


@pytest.mark.parametrize("status", [400, 422, 501])
@pytest.mark.anyio
async def test_relay_statuses_return_the_upstream_body(status):
    body = json.dumps(
        {
            "detail": [
                {"loc": ["body", "questions"], "msg": "bad", "type": "value_error"}
            ]
        }
    ).encode()
    session = _Session([_Response(status, body, "application/json")])

    result, errors, health_failed = await _route(session, relay_statuses=RELAY)

    assert isinstance(result, UpstreamResponse)
    assert result.status_code == status
    assert result.body == body
    assert result.content_type == "application/json"
    assert len(session.posted) == 1
    assert len(errors) == 1
    health_failed.assert_not_awaited()


@pytest.mark.anyio
async def test_a_status_outside_the_relay_set_keeps_the_value_error_funnel():
    session = _Session([_Response(404, b'{"detail": "not found"}', "application/json")])

    with pytest.raises(ValueError) as excinfo:
        await _route(session, relay_statuses=RELAY)

    assert not isinstance(excinfo.value, UpstreamServiceError)
    assert "Request failed: 404" in str(excinfo.value)


@pytest.mark.parametrize("status", [400, 422, 501])
@pytest.mark.anyio
async def test_without_relay_statuses_client_errors_still_raise_value_error(status):
    session = _Session(
        [_Response(status, b'{"detail": [{"msg": "bad"}]}', "application/json")]
    )

    with pytest.raises(ValueError) as excinfo:
        await _route(session, relay_statuses=None)

    assert not isinstance(excinfo.value, UpstreamServiceError)
    assert str(status) in str(excinfo.value)


def test_systemone_usage_maps_input_and_output_tokens():
    gateway = OpenAIGateway()

    assert gateway._extract_usage_from_result(
        {"usage": {"input_tokens": 17, "output_tokens": 2}}
    ) == {
        "prompt_tokens": 17,
        "completion_tokens": 2,
        "total_tokens": 19,
    }


@pytest.mark.anyio
async def test_systemone_success_records_usage_without_host_fallback():
    payload = {
        "model": ALIAS,
        "answers": {"tone": {"type": "noul", "noul": 0.9}},
        "usage": {"input_tokens": 17, "output_tokens": 2},
    }
    session = _Session(
        [_Response(200, json.dumps(payload).encode(), "application/json")]
    )
    gateway = OpenAIGateway()
    gateway.session = session
    entry = _entry(backend_type="llamacpp")
    emitted: dict = {}
    fetch = AsyncMock(return_value={"prompt_tokens": 999, "cached_tokens": 5})

    async def _success(
        request_id, model, instance, duration, usage_fields, endpoint_id, **kwargs
    ):
        emitted["usage"] = usage_fields

    with (
        patch.object(gateway, "_ensure_session", AsyncMock()),
        patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)),
        patch.object(gateway, "_fetch_last_generation_metrics", fetch),
        patch.object(gateway, "_emit_success", AsyncMock(side_effect=_success)),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=_host())),
        patch("app.gateway.health_store.mark_healthy", AsyncMock()),
        patch("app.gateway.routing_store", AsyncMock()),
    ):
        result = await gateway.route_request(
            model=ALIAS,
            endpoint="/v1/systemone",
            data={
                "model": ALIAS,
                "state": "The message is calm.",
                "questions": {"tone": {"type": "noul"}},
            },
            required_endpoint="/v1/systemone",
        )

    assert result == payload
    assert emitted["usage"] == {
        "prompt_tokens": 17,
        "completion_tokens": 2,
        "total_tokens": 19,
    }
    fetch.assert_not_awaited()
