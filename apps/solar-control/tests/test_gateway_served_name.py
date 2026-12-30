"""Translating between the alias and the name a backend is served under.

Solar routes on the alias, but SGLang reads `a:b` as base model `a` plus LoRA
adapter `b`, so a `name:tag` alias cannot be its served model name. The host
reports what it launched, and the gateway translates in both directions:
requests going out, `/v1/models` coming back.
"""

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from app.database.logs import GatewayLogger
from app.gateway import (
    _CACHED_FILL_WINDOW_S,
    _NEGATIVE_BACKOFF_BASE_S,
    _STREAM_USAGE_ENDPOINTS,
    OpenAIGateway,
)
from app.models import Host, HostStatus, RegistryEntry, WSMessageType
from app.models.virtual_model import VirtualModelContract, VirtualModelResponse

ALIAS = "deepseek-v4-flash:284b"
SERVED = "deepseek-v4-flash-284b"


class _Response:
    def __init__(self, status: int, payload=None, lines=()):
        self.status = status
        self._payload = payload
        self.content = _lines(lines)

    async def json(self):
        return self._payload


async def _lines(lines):
    for line in lines:
        yield line


class _RequestContext:
    def __init__(self, response: _Response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _RecordingSession:
    """Captures the body the gateway forwards upstream."""

    closed = False

    def __init__(self, response: _Response):
        self._response = response
        self.posted: dict = {}

    def get(self, *args, **kwargs):
        return _RequestContext(self._response)

    def post(self, url, *args, **kwargs):
        self.posted = kwargs.get("json") or {}
        return _RequestContext(self._response)


def _entry(**overrides) -> RegistryEntry:
    return RegistryEntry(
        **{
            "host_id": "host-1",
            "instance_id": "inst-1",
            "url": "http://test-host:3500",
            "api_key": "instance-api-key",
            "model_alias": ALIAS,
            "backend_type": "sglang",
            "served_model_name": SERVED,
            **overrides,
        }
    )


class TestOutgoingRequest:
    def test_the_model_becomes_the_name_the_backend_answers_to(self):
        body, injected = OpenAIGateway._upstream_body(
            _entry(), {"model": ALIAS, "stream": True}, stream=True
        )

        assert body["model"] == SERVED
        assert body["stream"] is True
        # The streaming relay asked for usage.
        assert body["stream_options"] == {"include_usage": True}
        assert injected is True

    def test_a_partial_name_the_client_used_is_replaced_too(self):
        """Routing resolves prefixes, so what arrives here need not be the alias."""
        body, injected = OpenAIGateway._upstream_body(
            _entry(), {"model": "deepseek-v4-flash"}
        )

        assert body["model"] == SERVED
        assert injected is False  # non-stream: nothing injected

    def test_a_backend_serving_the_alias_gets_the_body_untouched(self):
        """llama.cpp and HuggingFace have always seen the client's model string;
        rewriting theirs would be an unrelated behaviour change."""
        data = {"model": "qwen3.6", "stream": True}
        entry = _entry(
            model_alias="qwen3.6:35b",
            backend_type="llamacpp",
            served_model_name="qwen3.6:35b",
        )

        body, injected = OpenAIGateway._upstream_body(entry, data, stream=True)

        assert body["model"] == "qwen3.6"  # no model rewrite
        assert body["stream_options"] == {"include_usage": True}
        assert injected is True

    def test_a_host_that_reports_no_served_name_is_taken_at_its_word(self):
        """It is the host that ran the command, so silence means "the alias" —
        inventing a translation here would break instances it launched."""
        data = {"model": ALIAS}

        body, injected = OpenAIGateway._upstream_body(
            _entry(served_model_name=None), data
        )

        assert body is data
        assert injected is False

    def test_a_client_that_already_asked_for_usage_is_not_reinjected(self):
        """include_usage already set: the chunk belongs to the client, so the
        relay must pass it through — the injected flag reports that."""
        data = {
            "model": ALIAS,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        body, injected = OpenAIGateway._upstream_body(_entry(), data, stream=True)

        # Only the model translation happened; the client's stream_options
        # survived untouched and nothing was injected.
        assert body["stream_options"] == {"include_usage": True}
        assert injected is False

    def test_the_caller_s_body_is_not_mutated(self):
        data = {"model": ALIAS}

        OpenAIGateway._upstream_body(_entry(), data)

        assert data == {"model": ALIAS}

    def test_a_non_streaming_caller_is_not_injected(self):
        """The non-stream path reads usage straight off the JSON body, so it
        has no reason to touch stream_options."""
        body, injected = OpenAIGateway._upstream_body(
            _entry(), {"model": ALIAS, "stream": True}, stream=False
        )

        assert "stream_options" not in body
        assert injected is False

    def test_only_the_completions_endpoints_carry_stream_usage(self):
        """Both endpoints stream_request relays accept the option; anything
        else (embeddings, rerank) would reject an unknown body field."""
        assert _STREAM_USAGE_ENDPOINTS == {"/v1/chat/completions", "/v1/completions"}


class TestVirtualRequests:
    """A virtual name is a routing name: the router resolves it to an alias
    before an instance is picked, so the body must carry the name the
    backend actually answers."""

    def test_rewritten_even_when_the_backend_serves_the_alias(self):
        """vLLM is served the alias verbatim (served == alias), so without
        the virtual marker the name would sail through untranslated and the
        instance would 404 on it."""
        entry = _entry(model_alias=ALIAS, backend_type="vllm", served_model_name=ALIAS)

        body, injected = OpenAIGateway._upstream_body(
            entry, {"model": "core"}, virtual=True
        )

        assert body["model"] == ALIAS
        assert injected is False

    def test_rewritten_to_the_served_name_when_they_differ(self):
        """SGLang's colon-free served name wins over both the alias and the
        virtual name the client sent."""
        body, _ = OpenAIGateway._upstream_body(
            _entry(), {"model": "core"}, virtual=True
        )

        assert body["model"] == SERVED

    def test_the_rewrite_does_not_mutate_the_caller_s_body(self):
        entry = _entry(model_alias=ALIAS, backend_type="vllm", served_model_name=ALIAS)
        data = {"model": "core"}

        body, _ = OpenAIGateway._upstream_body(entry, data, virtual=True)

        assert body is not data
        assert data == {"model": "core"}

    def test_no_served_name_falls_back_to_the_alias(self):
        """Older hosts do not report a served name; the virtual name can
        never be answerable, so the alias — the only name that ever existed
        on the host side — stands in."""
        entry = _entry(served_model_name=None)
        data = {"model": "core"}

        body, _ = OpenAIGateway._upstream_body(entry, data, virtual=True)

        assert body["model"] == ALIAS
        assert data == {"model": "core"}


class TestStreamingUsage:
    """The SSE-aware relay: capture the terminal usage chunk and strip it
    when the gateway injected include_usage itself."""

    @staticmethod
    def _event(payload: str) -> list[bytes]:
        """A complete SSE event as response.content would yield it: the data
        line and the blank separator as separate lines."""
        return [f"data: {payload}\n".encode(), b"\n"]

    @staticmethod
    def _done() -> list[bytes]:
        return TestStreamingUsage._event("[DONE]")

    async def _run(self, lines, data=None, endpoint="/v1/chat/completions"):
        gateway = OpenAIGateway()
        session = _RecordingSession(_Response(200, lines=lines))
        gateway.session = session
        entry = _entry()
        host = Host(
            id="host-1",
            name="Test Host",
            url="http://test-host:8000",
            api_key="host-api-key",
            status=HostStatus.ONLINE,
        )
        emitted = {}

        async def _success(
            request_id, model, instance, duration, usage_fields, endpoint_id, **kwargs
        ):
            emitted["usage"] = usage_fields

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
            ),
            # No host here: stub the usage-fill probe so a usage block without
            # the cached split cannot open a real poll session and resolve
            # test-host over live DNS.
            patch.object(
                gateway,
                "_fetch_last_generation_metrics",
                AsyncMock(return_value=None),
            ),
            patch.object(gateway, "_emit_success", AsyncMock(side_effect=_success)),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
            patch("app.gateway.health_store.mark_healthy", AsyncMock()),
            patch("app.gateway.routing_store", AsyncMock()),
        ):
            chunks = [
                chunk
                async for chunk in gateway.stream_request(
                    model=ALIAS,
                    endpoint=endpoint,
                    data=data or {"model": ALIAS, "stream": True},
                )
            ]

        return chunks, session.posted, emitted

    @pytest.mark.anyio
    async def test_chat_completions_gets_include_usage_injected(self):
        _chunks, posted, _emitted = await self._run(
            self._event('{"choices":[{"delta":{"content":"hi"}}]}') + self._done()
        )

        assert posted["stream_options"] == {"include_usage": True}

    @pytest.mark.anyio
    async def test_legacy_completions_gets_include_usage_injected(self):
        """/v1/completions is relayed by stream_request too, so without the
        option its tokens would fall back to the host's last-generation
        endpoint on every request."""
        usage_chunk = json.dumps(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 34,
                    "total_tokens": 46,
                },
            }
        )
        chunks, posted, emitted = await self._run(
            self._event('{"choices":[{"text":"hi"}]}')
            + self._event(usage_chunk)
            + self._done(),
            endpoint="/v1/completions",
        )

        assert posted["stream_options"] == {"include_usage": True}
        assert chunks == [
            b'data: {"choices":[{"text":"hi"}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        assert emitted["usage"] == {
            "prompt_tokens": 12,
            "completion_tokens": 34,
            "total_tokens": 46,
        }

    @pytest.mark.anyio
    async def test_the_injected_usage_chunk_is_captured_and_stripped(self):
        usage_chunk = json.dumps(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 341,
                    "completion_tokens": 72,
                    "total_tokens": 413,
                    "prompt_tokens_details": {"cached_tokens": 282},
                },
            }
        )
        chunks, _posted, emitted = await self._run(
            self._event('{"choices":[{"delta":{"content":"hi"}}]}')
            + self._event(usage_chunk)
            + self._done()
        )

        # The usage chunk is dropped; content and [DONE] pass through.
        assert chunks == [
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        assert emitted["usage"] == {
            "prompt_tokens": 341,
            "completion_tokens": 72,
            "total_tokens": 413,
            "cached_tokens": 282,
        }

    @pytest.mark.anyio
    async def test_a_client_asked_for_usage_keeps_its_usage_chunk(self):
        usage_chunk = json.dumps(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 341,
                    "completion_tokens": 72,
                    "total_tokens": 413,
                },
            }
        )
        chunks, _posted, emitted = await self._run(
            self._event('{"choices":[{"delta":{"content":"hi"}}]}')
            + self._event(usage_chunk)
            + self._done(),
            data={
                "model": ALIAS,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )

        usages = [c for c in chunks if b"usage" in c]
        assert len(usages) == 1
        assert emitted["usage"]["prompt_tokens"] == 341

    @pytest.mark.anyio
    async def test_usage_on_a_content_chunk_is_captured_but_not_dropped(self):
        """A backend that attaches usage to the finish chunk (non-empty
        choices) must keep that chunk: the relay captures the usage but
        only strips usage-ONLY terminal chunks, so finish_reason and any
        trailing content reach the client."""
        content_with_usage = json.dumps(
            {
                "choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            }
        )
        chunks, _posted, emitted = await self._run(
            self._event(content_with_usage) + self._done()
        )

        assert len(chunks) == 2  # content chunk passed through, [DONE] too
        assert b'"finish_reason": "stop"' in chunks[0]
        assert emitted["usage"]["prompt_tokens"] == 1

    @pytest.mark.anyio
    async def test_no_usage_chunk_falls_back_to_the_host_with_a_recency_bound(self):
        gateway = OpenAIGateway()
        session = _RecordingSession(_Response(200, lines=[b'data: {"choices":[]}\n\n']))
        gateway.session = session
        entry = _entry()
        host = Host(
            id="host-1",
            name="Test Host",
            url="http://test-host:8000",
            api_key="host-api-key",
            status=HostStatus.ONLINE,
        )
        called = {}

        async def _fetch(host_id, instance_id, within_s=None):
            called["within_s"] = within_s
            return {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
            ),
            patch.object(
                gateway, "_fetch_last_generation_metrics", AsyncMock(side_effect=_fetch)
            ),
            patch.object(gateway, "_emit_success", AsyncMock()),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
            patch("app.gateway.health_store.mark_healthy", AsyncMock()),
            patch("app.gateway.routing_store", AsyncMock()),
        ):
            chunks = [
                chunk
                async for chunk in gateway.stream_request(
                    model=ALIAS,
                    endpoint="/v1/chat/completions",
                    data={"model": ALIAS, "stream": True},
                )
            ]

        assert chunks == [b'data: {"choices":[]}\n\n']
        assert called["within_s"] == 5

    @pytest.mark.anyio
    async def test_a_usage_chunk_without_the_cached_split_gets_it_from_the_host(self):
        """The terminal chunk carries the counts but omits
        prompt_tokens_details; the host fills the cached split, bounded to
        the window, without clobbering the upstream counts."""
        usage_chunk = json.dumps(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 341,
                    "completion_tokens": 72,
                    "total_tokens": 413,
                },
            }
        )
        gateway = OpenAIGateway()
        session = _RecordingSession(
            _Response(
                200,
                lines=self._event('{"choices":[{"delta":{"content":"hi"}}]}')
                + self._event(usage_chunk)
                + self._done(),
            )
        )
        gateway.session = session
        entry = _entry()
        host = Host(
            id="host-1",
            name="Test Host",
            url="http://test-host:8000",
            api_key="host-api-key",
            status=HostStatus.ONLINE,
        )
        called = {}

        async def _fetch(host_id, instance_id, within_s=None):
            called["within_s"] = within_s
            return {
                "prompt_tokens": 999,
                "completion_tokens": 111,
                "total_tokens": 1110,
                "cached_tokens": 300,
                "source": "log",
            }

        emitted = {}

        async def _success(
            request_id, model, instance, duration, usage_fields, endpoint_id, **kwargs
        ):
            emitted["usage"] = usage_fields

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
            ),
            patch.object(
                gateway, "_fetch_last_generation_metrics", AsyncMock(side_effect=_fetch)
            ),
            patch.object(gateway, "_emit_success", AsyncMock(side_effect=_success)),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
            patch("app.gateway.health_store.mark_healthy", AsyncMock()),
            patch("app.gateway.routing_store", AsyncMock()),
        ):
            chunks = [
                chunk
                async for chunk in gateway.stream_request(
                    model=ALIAS,
                    endpoint="/v1/chat/completions",
                    data={"model": ALIAS, "stream": True},
                )
            ]

        # The usage-only chunk was stripped, content and [DONE] pass through.
        assert chunks == [
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        # Counts are upstream-attributed, so only the split is borrowed and
        # the fill tolerates an older record.
        assert called["within_s"] == _CACHED_FILL_WINDOW_S
        assert emitted["usage"]["prompt_tokens"] == 341
        assert emitted["usage"]["completion_tokens"] == 72
        assert emitted["usage"]["total_tokens"] == 413
        assert emitted["usage"]["cached_tokens"] == 300


class TestAdvertisedModels:
    def test_both_payload_shapes_get_the_alias_back(self):
        payload = {
            "models": [
                {"name": SERVED, "model": SERVED, "capabilities": ["completion"]}
            ],
            "data": [{"id": SERVED, "object": "model"}],
        }

        patched = OpenAIGateway._restore_alias_in_models(payload, _entry())

        assert patched["models"][0]["name"] == ALIAS
        assert patched["models"][0]["model"] == ALIAS
        assert patched["models"][0]["capabilities"] == ["completion"]
        assert patched["data"][0]["id"] == ALIAS

    def test_an_unrelated_name_is_left_alone(self):
        payload = {"data": [{"id": "some-other-model"}]}

        patched = OpenAIGateway._restore_alias_in_models(payload, _entry())

        assert patched["data"][0]["id"] == "some-other-model"

    @pytest.mark.anyio
    async def test_the_advertised_id_is_the_one_clients_can_route_to(self):
        """A client discovers models here and sends the id straight back, so an
        id only SGLang knows would 404 on the next call."""
        gateway = OpenAIGateway()
        gateway._poll_session = _RecordingSession(
            _Response(200, {"models": [], "data": [{"id": SERVED, "object": "model"}]})
        )

        with patch(
            "app.gateway.registry_store.get_registry",
            AsyncMock(return_value={ALIAS: [_entry()]}),
        ):
            result = await gateway.get_available_models()

        assert [m["id"] for m in result["data"]] == [ALIAS]


@pytest.mark.anyio
async def test_a_streamed_request_reaches_the_backend_translated():
    """The wiring, not just the helper: what actually goes on the wire."""
    gateway = OpenAIGateway()
    session = _RecordingSession(_Response(200, lines=[b"data: {}\n"]))
    gateway.session = session
    entry = _entry()
    host = Host(
        id="host-1",
        name="Test Host",
        url="http://test-host:8000",
        api_key="host-api-key",
        status=HostStatus.ONLINE,
    )

    with (
        patch.object(gateway, "_ensure_session", AsyncMock()),
        patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)),
        patch.object(
            gateway, "_fetch_last_generation_metrics", AsyncMock(return_value={})
        ),
        patch.object(gateway, "_emit_success", AsyncMock()),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
        patch("app.gateway.health_store.mark_healthy", AsyncMock()),
        patch("app.gateway.routing_store", AsyncMock()),
    ):
        chunks = [
            chunk
            async for chunk in gateway.stream_request(
                model=ALIAS,
                endpoint="/v1/chat/completions",
                data={"model": ALIAS, "stream": True},
            )
        ]

    assert chunks == [b"data: {}\n"]
    assert session.posted["model"] == SERVED


@pytest.mark.anyio
async def test_a_streamed_virtual_request_reaches_the_backend_resolved():
    """The wiring, not just the helper: a request under a virtual name must
    reach the instance under the alias it serves. vLLM answers the alias
    verbatim, so an untranslated body would 404 at the instance."""
    gateway = OpenAIGateway()
    session = _RecordingSession(_Response(200, lines=[b"data: {}\n"]))
    gateway.session = session
    entry = _entry(model_alias=ALIAS, backend_type="vllm", served_model_name=ALIAS)
    virtual = VirtualModelResponse(
        id="00000000-0000-0000-0000-000000000001",
        name="core",
        targets=[ALIAS],
        contract=VirtualModelContract(),
    )
    host = Host(
        id="host-1",
        name="Test Host",
        url="http://test-host:8000",
        api_key="host-api-key",
        status=HostStatus.ONLINE,
    )

    with (
        patch.object(gateway, "_ensure_session", AsyncMock()),
        patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)),
        patch.object(
            gateway, "_fetch_last_generation_metrics", AsyncMock(return_value={})
        ),
        patch.object(gateway, "_emit_success", AsyncMock()),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
        patch("app.gateway.health_store.mark_healthy", AsyncMock()),
        patch("app.gateway.routing_store", AsyncMock()),
        patch(
            "app.services.virtual_model_cache.virtual_model_cache.get_all",
            return_value=[virtual],
        ),
        patch(
            "app.redis_state.registry_store.get_registry",
            new=AsyncMock(return_value={ALIAS: [entry]}),
        ),
    ):
        chunks = [
            chunk
            async for chunk in gateway.stream_request(
                model="core",
                endpoint="/v1/chat/completions",
                data={"model": "core", "stream": True},
            )
        ]

    assert chunks == [b"data: {}\n"]
    assert session.posted["model"] == ALIAS


class TestRegistryEntry:
    def test_the_ws_instance_payload_carries_the_served_name(self):
        entry = RegistryEntry.from_ws_instance(
            host_id="host-1",
            host_url="http://test-host:8000",
            host_api_key="k",
            instance={
                "id": "inst-1",
                "alias": ALIAS,
                "backend_type": "sglang",
                "served_model_name": SERVED,
                "port": 3500,
            },
        )

        assert entry.served_model_name == SERVED

    def test_the_http_instance_payload_carries_the_served_name(self):
        entry = RegistryEntry.from_http_instance(
            host_id="host-1",
            host_url="http://test-host:8000",
            host_api_key="k",
            instance={
                "id": "inst-1",
                "port": 3500,
                "served_model_name": SERVED,
                "config": {"alias": ALIAS, "backend_type": "sglang"},
            },
        )

        assert entry.served_model_name == SERVED

    def test_the_http_poll_cache_keeps_it_for_the_ws_shape(self):
        """The cache re-seeded from polling is read back through
        from_ws_instance, so dropping it there would strand the translation."""
        cached = OpenAIGateway._ws_cache_from_http_instances(
            [
                {
                    "id": "inst-1",
                    "port": 3500,
                    "served_model_name": SERVED,
                    "config": {"alias": ALIAS, "backend_type": "sglang"},
                }
            ]
        )

        assert cached[0]["served_model_name"] == SERVED

    def test_an_older_host_leaves_it_unset(self):
        entry = RegistryEntry.from_ws_instance(
            host_id="host-1",
            host_url="http://test-host:8000",
            host_api_key="k",
            instance={"id": "inst-1", "alias": "qwen3.6:35b", "port": 3500},
        )

        assert entry.served_model_name is None


class TestCachedTokensFlow:
    """The prompt-cache split survives from the upstream, through the emit
    path, into the persisted request row -- and the host fills it when the
    upstream omits it."""

    @staticmethod
    def _host() -> Host:
        return Host(
            id="host-1",
            name="Test Host",
            url="http://test-host:8000",
            api_key="host-api-key",
            status=HostStatus.ONLINE,
        )

    @pytest.mark.anyio
    async def test_cached_tokens_survive_into_the_persisted_request_row(self):
        """The summary queued for the gateway_requests insert carries the
        cached split next to the prompt count."""
        logger = GatewayLogger()
        summary = await logger.log_event(
            {
                "type": WSMessageType.REQUEST_SUCCESS,
                "data": {
                    "request_id": "req-cached-1",
                    "prompt_tokens": 341,
                    "completion_tokens": 72,
                    "total_tokens": 413,
                    "cached_tokens": 282,
                    "duration": 1.0,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            }
        )

        assert summary is not None
        assert summary.prompt_tokens == 341
        assert summary.cached_tokens == 282
        queued = logger._request_buffer[-1]
        assert queued["request_id"] == "req-cached-1"
        assert queued["cached_tokens"] == 282

    @pytest.mark.anyio
    async def test_a_no_usage_upstream_still_gets_a_cached_split_from_the_host(self):
        """The upstream can omit usage entirely; the host's last-generation
        fill keeps the request measurable (the non-streaming fallback)."""
        gateway = OpenAIGateway()
        session = _RecordingSession(
            _Response(
                200,
                payload={
                    "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]
                },
            )
        )
        gateway.session = session
        entry = _entry()
        host = self._host()
        fetched = {}

        async def _fetch(host_id, instance_id, within_s=None):
            fetched["within_s"] = within_s
            return {
                "prompt_tokens": 500,
                "completion_tokens": 100,
                "total_tokens": 600,
                "cached_tokens": 300,
                "source": "log",
            }

        emitted = {}

        async def _success(
            request_id, model, instance, duration, usage_fields, endpoint_id, **kwargs
        ):
            emitted["usage"] = usage_fields

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
            ),
            patch.object(
                gateway, "_fetch_last_generation_metrics", AsyncMock(side_effect=_fetch)
            ),
            patch.object(gateway, "_emit_success", AsyncMock(side_effect=_success)),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
            patch("app.gateway.health_store.mark_healthy", AsyncMock()),
            patch("app.gateway.routing_store", AsyncMock()),
        ):
            await gateway.route_request(
                model=ALIAS,
                endpoint="/v1/chat/completions",
                data={"model": ALIAS},
            )

        assert emitted["usage"]["prompt_tokens"] == 500
        assert emitted["usage"]["completion_tokens"] == 100
        assert emitted["usage"]["total_tokens"] == 600
        assert emitted["usage"]["cached_tokens"] == 300
        assert fetched["within_s"] is None  # non-streaming fallback is unbounded

    @pytest.mark.anyio
    async def test_the_host_only_fills_holes_and_never_clobbers_the_upstream(self):
        """When the upstream reports counts but omits prompt_tokens_details,
        the host fills cached_tokens while the upstream prompt_tokens win."""
        gateway = OpenAIGateway()
        session = _RecordingSession(
            _Response(
                200,
                payload={
                    "choices": [
                        {"message": {"content": "hi"}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 100,
                        "total_tokens": 600,
                    },
                },
            )
        )
        gateway.session = session
        entry = _entry()
        host = self._host()
        fetched = {}

        async def _fetch(host_id, instance_id, within_s=None):
            fetched["within_s"] = within_s
            return {
                "prompt_tokens": 999,
                "completion_tokens": 111,
                "total_tokens": 1110,
                "cached_tokens": 300,
                "source": "log",
            }

        emitted = {}

        async def _success(
            request_id, model, instance, duration, usage_fields, endpoint_id, **kwargs
        ):
            emitted["usage"] = usage_fields

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
            ),
            patch.object(
                gateway, "_fetch_last_generation_metrics", AsyncMock(side_effect=_fetch)
            ),
            patch.object(gateway, "_emit_success", AsyncMock(side_effect=_success)),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
            patch("app.gateway.health_store.mark_healthy", AsyncMock()),
            patch("app.gateway.routing_store", AsyncMock()),
        ):
            await gateway.route_request(
                model=ALIAS,
                endpoint="/v1/chat/completions",
                data={"model": ALIAS},
            )

        assert emitted["usage"]["prompt_tokens"] == 500
        assert emitted["usage"]["completion_tokens"] == 100
        assert emitted["usage"]["total_tokens"] == 600
        assert emitted["usage"]["cached_tokens"] == 300
        # Counts are already attributed; the split borrow tolerates age.
        assert fetched["within_s"] == _CACHED_FILL_WINDOW_S

    @pytest.mark.anyio
    async def test_a_huggingface_instance_never_triggers_the_host_fallback(self):
        """HuggingFace has no cached split to offer; the round-trip would be
        pure waste."""
        gateway = OpenAIGateway()
        session = _RecordingSession(
            _Response(
                200,
                payload={
                    "choices": [
                        {"message": {"content": "hi"}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                },
            )
        )
        gateway.session = session
        entry = _entry(backend_type="huggingface_causal")
        host = self._host()
        emitted = {}

        async def _success(
            request_id, model, instance, duration, usage_fields, endpoint_id, **kwargs
        ):
            emitted["usage"] = usage_fields

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
            ),
            patch.object(gateway, "_fetch_last_generation_metrics", AsyncMock()),
            patch.object(gateway, "_emit_success", AsyncMock(side_effect=_success)),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
            patch("app.gateway.health_store.mark_healthy", AsyncMock()),
            patch("app.gateway.routing_store", AsyncMock()),
        ):
            await gateway.route_request(
                model=ALIAS,
                endpoint="/v1/chat/completions",
                data={"model": ALIAS},
            )

            gateway._fetch_last_generation_metrics.assert_not_called()

        assert "cached_tokens" not in emitted["usage"]

    @pytest.mark.anyio
    async def test_a_splitless_backend_is_remembered_so_later_requests_skip_the_fetch(
        self,
    ):
        """One negative host answer caches the instance: the next request
        does not pay another round-trip that can never fill the split."""
        gateway = OpenAIGateway()
        usage = {
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 100,
                "total_tokens": 600,
            },
        }
        session = _RecordingSession(_Response(200, payload=usage))
        gateway.session = session
        entry = _entry()
        host = self._host()
        emitted = []

        async def _fetch(host_id, instance_id, within_s=None):
            # The host has no cached split either: old backend build.
            return {
                "prompt_tokens": 999,
                "completion_tokens": 111,
                "total_tokens": 1110,
            }

        async def _success(
            request_id, model, instance, duration, usage_fields, endpoint_id, **kwargs
        ):
            emitted.append(usage_fields)

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
            ),
            patch.object(
                gateway, "_fetch_last_generation_metrics", AsyncMock(side_effect=_fetch)
            ),
            patch.object(gateway, "_emit_success", AsyncMock(side_effect=_success)),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
            patch("app.gateway.health_store.mark_healthy", AsyncMock()),
            patch("app.gateway.routing_store", AsyncMock()),
        ):
            fetch_mock = gateway._fetch_last_generation_metrics
            for _ in range(2):
                await gateway.route_request(
                    model=ALIAS,
                    endpoint="/v1/chat/completions",
                    data={"model": ALIAS},
                )

            assert len(emitted) == 2
            # First request asked the host, second one skipped the round-trip.
            assert fetch_mock.call_count == 1
            # Neither response carries a cached split (the gap stayed a gap).
            assert all("cached_tokens" not in e for e in emitted)
            # Upstream counts were never clobbered.
            assert emitted[0]["prompt_tokens"] == 500

    @pytest.mark.anyio
    async def test_a_backend_that_supplies_the_split_is_not_negatively_cached(self):
        """A host that answers with cached_tokens proves the split exists, so
        later requests keep asking (the cache never grows stale)."""
        gateway = OpenAIGateway()
        usage = {
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 100,
                "total_tokens": 600,
            },
        }
        session = _RecordingSession(_Response(200, payload=usage))
        gateway.session = session
        entry = _entry()
        host = self._host()
        emitted = []

        async def _fetch(host_id, instance_id, within_s=None):
            return {
                "prompt_tokens": 999,
                "completion_tokens": 111,
                "total_tokens": 1110,
                "cached_tokens": 300,
            }

        async def _success(
            request_id, model, instance, duration, usage_fields, endpoint_id, **kwargs
        ):
            emitted.append(usage_fields)

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
            ),
            patch.object(
                gateway, "_fetch_last_generation_metrics", AsyncMock(side_effect=_fetch)
            ),
            patch.object(gateway, "_emit_success", AsyncMock(side_effect=_success)),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
            patch("app.gateway.health_store.mark_healthy", AsyncMock()),
            patch("app.gateway.routing_store", AsyncMock()),
        ):
            fetch_mock = gateway._fetch_last_generation_metrics
            for _ in range(2):
                await gateway.route_request(
                    model=ALIAS,
                    endpoint="/v1/chat/completions",
                    data={"model": ALIAS},
                )

            assert len(emitted) == 2
            assert fetch_mock.call_count == 2
            assert all(e["cached_tokens"] == 300 for e in emitted)

    @pytest.mark.anyio
    async def test_a_failed_host_fetch_never_arms_the_negative_cache(self):
        """A transient failure (``None``: timeout, non-200, out-of-window)
        must not be mistaken for a split-less backend -- the memory of a
        working fill would be poisoned by a blip, so the next request retries
        the round-trip."""
        gateway = OpenAIGateway()
        usage = {
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 100,
                "total_tokens": 600,
            },
        }
        session = _RecordingSession(_Response(200, payload=usage))
        gateway.session = session
        entry = _entry()
        host = self._host()
        emitted = []

        async def _fetch(host_id, instance_id, within_s=None):
            return None  # host unreachable / generation out of window

        async def _success(
            request_id, model, instance, duration, usage_fields, endpoint_id, **kwargs
        ):
            emitted.append(usage_fields)

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
            ),
            patch.object(
                gateway, "_fetch_last_generation_metrics", AsyncMock(side_effect=_fetch)
            ),
            patch.object(gateway, "_emit_success", AsyncMock(side_effect=_success)),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
            patch("app.gateway.health_store.mark_healthy", AsyncMock()),
            patch("app.gateway.routing_store", AsyncMock()),
        ):
            fetch_mock = gateway._fetch_last_generation_metrics
            for _ in range(2):
                await gateway.route_request(
                    model=ALIAS,
                    endpoint="/v1/chat/completions",
                    data={"model": ALIAS},
                )

            assert len(emitted) == 2
            # Failed fetches never arm the cache: both requests tried again.
            assert fetch_mock.call_count == 2
            assert all("cached_tokens" not in e for e in emitted)
            # Upstream counts were never clobbered by the failed fallback.
            assert emitted[0]["prompt_tokens"] == 500

    @pytest.mark.anyio
    async def test_cached_tokens_out_of_bounds_are_dropped_at_ingest(self):
        """A cached split larger than the prompt count, or negative, is a
        backend artifact: it must not reach the persisted row (NULL instead)."""
        cases = [
            (5000, 100, None),  # exceeds prompt
            (-5, 100, None),  # negative
            (80, 100, 80),  # valid split survives
        ]
        for cached, prompt, expected in cases:
            gateway = OpenAIGateway()
            session = _RecordingSession(
                _Response(
                    200,
                    payload={
                        "choices": [
                            {"message": {"content": "hi"}, "finish_reason": "stop"}
                        ],
                        "usage": {
                            "prompt_tokens": prompt,
                            "completion_tokens": 20,
                            "total_tokens": prompt + 20,
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
                    },
                )
            )
            gateway.session = session
            entry = _entry()
            host = self._host()
            emitted = {}

            async def _broadcast(
                event_data,
                *,
                endpoint_id=None,
                api_key_id=None,
                api_key_name=None,
                _target=emitted,
            ):
                _target["data"] = event_data["data"]

            with (
                patch.object(gateway, "_ensure_session", AsyncMock()),
                patch.object(
                    gateway,
                    "_broadcast_routing_event",
                    AsyncMock(side_effect=_broadcast),
                ),
                patch.object(
                    gateway, "_find_instance_or_retry", AsyncMock(return_value=entry)
                ),
                patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
                patch("app.gateway.health_store.mark_healthy", AsyncMock()),
                patch("app.gateway.routing_store", AsyncMock()),
            ):
                await gateway.route_request(
                    model=ALIAS,
                    endpoint="/v1/chat/completions",
                    data={"model": ALIAS},
                )

            if expected is None:
                assert "cached_tokens" not in emitted["data"]
            else:
                assert emitted["data"]["cached_tokens"] == expected


class _FakeClock:
    """A controllable ``time.monotonic`` for the backoff tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class TestNegativeCacheEscalation:
    """The escalating re-probe backoff (#100): a race-derived loss suppresses
    fills only for the base interval, not the full 60s TTL, and the
    per-source attribution counters make a NULL rate diagnosable."""

    def _entry(self) -> RegistryEntry:
        return RegistryEntry(
            host_id="host-1",
            instance_id="inst-1",
            url="http://test-host:3500",
            api_key="instance-api-key",
            model_alias=ALIAS,
            backend_type="sglang",
            served_model_name=SERVED,
        )

    @pytest.mark.anyio
    async def test_first_split_less_answer_skips_but_a_later_one_retries(self):
        """The re-probe: a race-derived loss suppresses fills only for the
        base interval -- the next request gets a fresh attempt instead of
        being blanket-skipped for the whole 60s TTL."""
        gateway = OpenAIGateway()
        clock = _FakeClock()
        entry = self._entry()
        usage_fields = {"prompt_tokens": 500, "completion_tokens": 100}
        fetches: list = []

        async def _fetch(host_id, instance_id, within_s=None):
            fetches.append(clock.now)
            return {}  # split-less: the derivation lost the race

        with (
            patch("app.gateway.time.monotonic", clock),
            patch.object(gateway, "_fetch_last_generation_metrics", _fetch),
        ):
            await gateway._fill_usage_gaps(dict(usage_fields), entry)  # miss: arm 4s
            clock.now += 1  # inside the base interval: the round-trip is skipped
            await gateway._fill_usage_gaps(dict(usage_fields), entry)
            clock.now += _NEGATIVE_BACKOFF_BASE_S + 1  # past the base interval
            # After the base interval elapses the fill is retried.
            await gateway._fill_usage_gaps(dict(usage_fields), entry)

        assert len(fetches) == 2

    @pytest.mark.anyio
    async def test_backoff_grows_with_consecutive_misses_and_caps_at_the_ttl(self):
        """Consecutive split-less misses double the skip window (4, 8, 16, 32,
        then capped at the 60s TTL) -- a genuinely split-less build pays at
        most one round-trip per window, not per request."""
        gateway = OpenAIGateway()
        clock = _FakeClock()
        entry = self._entry()
        usage_fields = {"prompt_tokens": 500, "completion_tokens": 100}
        fetches: list = []

        async def _fetch(host_id, instance_id, within_s=None):
            fetches.append(clock.now)
            return {}  # split-less: the backoff doubles each consecutive miss

        with (
            patch("app.gateway.time.monotonic", clock),
            patch.object(gateway, "_fetch_last_generation_metrics", _fetch),
        ):
            for _ in range(61):  # 61 requests at 1s spacing
                await gateway._fill_usage_gaps(dict(usage_fields), entry)
                clock.now += 1

        assert len(fetches) == 5  # t=0, 4, 12, 28, 60 (the capped window)

    @pytest.mark.anyio
    async def test_a_split_hit_resets_the_backoff(self):
        """A successful fill proves the build can emit, so the next split-less
        answer arms only the base window again."""
        gateway = OpenAIGateway()
        clock = _FakeClock()
        entry = self._entry()
        usage_fields = {"prompt_tokens": 500, "completion_tokens": 100}
        fetches: list = []
        answers = [
            {},  # call 1: split-less, the base window arms (4s)
            {"prompt_tokens": 999, "completion_tokens": 111, "cached_tokens": 300},
            {},  # call 3: the hit reset the backoff, so the base window re-arms
            {},  # call 5: the base 4s window expired -> retried
        ]

        async def _fetch(host_id, instance_id, within_s=None):
            fetches.append(clock.now)
            return answers.pop(0)

        with (
            patch("app.gateway.time.monotonic", clock),
            patch.object(gateway, "_fetch_last_generation_metrics", _fetch),
        ):
            # call 1 at t=1000: fetch, split-less -> miss 1, the base window
            # arms (deadline 1004).
            await gateway._fill_usage_gaps(dict(usage_fields), entry)
            clock.now += 1
            # call 2 at t=1001: inside the base window -> skipped.
            await gateway._fill_usage_gaps(dict(usage_fields), entry)
            clock.now += 10
            # call 3 at t=1011: past the base window -> fetch, the HIT resets
            # the miss count to 0.
            await gateway._fill_usage_gaps(dict(usage_fields), entry)
            clock.now += 1
            # call 4 at t=1012: the reset means the next split-less answer
            # arms only the base window again, so this call is skipped.
            await gateway._fill_usage_gaps(dict(usage_fields), entry)
            clock.now += 5
            # call 5 at t=1017: the base 4s window expired -> retried.
            await gateway._fill_usage_gaps(dict(usage_fields), entry)

            assert len(fetches) == 4

    @pytest.mark.anyio
    async def test_attribution_counters_count_each_mechanism(self):
        """The three mechanisms that produce NULL rows are countable:
        upstream split, host fill success, negative-cache skip."""
        gateway = OpenAIGateway()
        clock = _FakeClock()
        entry = self._entry()
        usage_fields = {"prompt_tokens": 500, "completion_tokens": 100}
        answers = [
            {},  # split-less: the derivation lost the race, arm the base window
            {"prompt_tokens": 999, "completion_tokens": 111, "cached_tokens": 300},
        ]

        async def _fetch(host_id, instance_id, within_s=None):
            return answers.pop(0)

        with (
            patch("app.gateway.time.monotonic", clock),
            patch.object(gateway, "_fetch_last_generation_metrics", _fetch),
        ):
            await gateway._fill_usage_gaps(
                dict(usage_fields), entry
            )  # miss: skip armed
            clock.now += 1  # inside the base window
            skipped = await gateway._fill_usage_gaps(dict(usage_fields), entry)
            key = "host-1/inst-1"
            assert gateway._attribution[key]["skip"] == 1
            assert "cached_tokens" not in skipped
            clock.now += _NEGATIVE_BACKOFF_BASE_S + 1  # past the window
            filled = await gateway._fill_usage_gaps(dict(usage_fields), entry)  # hit
            assert gateway._attribution[key]["host_fill_success"] == 1
            assert filled["cached_tokens"] == 300
