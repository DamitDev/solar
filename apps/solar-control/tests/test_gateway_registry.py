from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from app.gateway import OpenAIGateway
from app.models import Host, HostStatus, RegistryEntry


class _Response:
    def __init__(self, status: int, payload=None):
        self.status = status
        self._payload = payload

    async def json(self):
        return self._payload


class _RequestContext:
    def __init__(self, response: _Response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _Session:
    closed = False

    def __init__(self, response: _Response):
        self._response = response

    def get(self, *args, **kwargs):
        return _RequestContext(self._response)


class _URLSession:
    closed = False

    def __init__(self, responses: dict[str, _Response]):
        self._responses = responses

    def get(self, url, *args, **kwargs):
        return _RequestContext(self._responses[url])


class _RaisingSession:
    """Connection-level failure — drives poll_host's Redis-cache fallback."""

    closed = False

    def get(self, *args, **kwargs):
        raise ConnectionError("host unreachable")


@pytest.fixture
def host():
    return Host(
        id="host-1",
        name="Test Host",
        url="http://test-host:8000",
        api_key="host-api-key",
        status=HostStatus.ONLINE,
    )


@pytest.mark.anyio
async def test_refresh_recovers_connected_host_with_empty_instance_cache(host):
    instances = [
        {
            "id": "inst-1",
            "status": "running",
            "port": 3500,
            "supported_endpoints": ["/v1/chat/completions", "/v1/models"],
            "config": {
                "alias": "model-a",
                "api_key": "instance-api-key",
                "backend_type": "llamacpp",
            },
        }
    ]

    gateway = OpenAIGateway()
    gateway._poll_session = _Session(_Response(200, instances))

    with (
        patch("app.gateway.host_db.get_all_hosts", AsyncMock(return_value=[host])),
        patch("app.gateway.host_db.update_host_status", AsyncMock()),
        patch(
            "app.socketio_app.host_handlers.is_host_connected",
            AsyncMock(return_value=True),
        ),
        patch(
            "app.socketio_app.host_handlers.get_host_instances",
            AsyncMock(return_value=[]),
        ),
        patch(
            "app.gateway.host_store.get_disconnect_time", AsyncMock(return_value=None)
        ),
        patch("app.gateway.host_store.set_host_instances", AsyncMock()) as set_cache,
        patch("app.gateway.registry_store.set_registry", AsyncMock()) as set_registry,
    ):
        await gateway.refresh_model_registry()

    set_cache.assert_awaited_once_with(
        "host-1",
        [
            {
                "id": "inst-1",
                "alias": "model-a",
                "status": "running",
                "port": 3500,
                "supported_endpoints": ["/v1/chat/completions", "/v1/models"],
                "served_model_name": None,
                "capabilities": None,
                "backend_type": "llamacpp",
                "api_key": "instance-api-key",
                "managed_by": None,
                "intent_id": None,
                "model_source": None,
                "priority": None,
            }
        ],
    )

    registry = set_registry.await_args.args[0]
    assert list(registry) == ["model-a"]
    assert registry["model-a"][0].instance_id == "inst-1"
    assert registry["model-a"][0].api_key == "instance-api-key"


@pytest.mark.anyio
async def test_refresh_keeps_previous_registry_when_polling_fails(host):
    """The only host is unreachable, so its alias must be carried forward."""
    previous = {
        "model-a": [
            RegistryEntry(
                host_id="host-1",
                instance_id="inst-1",
                url="http://test-host:3500",
                api_key="key",
                model_alias="model-a",
            )
        ]
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _Session(_Response(503))

    with (
        patch("app.gateway.host_db.get_all_hosts", AsyncMock(return_value=[host])),
        patch("app.gateway.host_db.update_host_status", AsyncMock()),
        patch(
            "app.socketio_app.host_handlers.is_host_connected",
            AsyncMock(return_value=False),
        ),
        patch(
            "app.gateway.host_store.get_disconnect_time", AsyncMock(return_value=None)
        ),
        patch("app.gateway.host_store.get_host_instances", AsyncMock(return_value=[])),
        patch(
            "app.gateway.registry_store.get_registry", AsyncMock(return_value=previous)
        ),
        patch("app.gateway.registry_store.set_registry", AsyncMock()) as set_registry,
    ):
        await gateway.refresh_model_registry()

    # The registry is always written; the carry-forward is what preserves the
    # alias, so assert on the surviving entry rather than on "we wrote nothing".
    registry = set_registry.await_args.args[0]
    assert [e.instance_id for e in registry["model-a"]] == ["inst-1"]


@pytest.mark.anyio
async def test_refresh_drops_stale_alias_on_healthy_host_when_another_host_fails():
    """A dead host must not freeze de-registration on the hosts that answered.

    The healthy host now reports zero running instances, so its alias is gone
    for real and has to leave the registry; the unreachable host's alias has
    no fresh evidence either way and is carried forward.
    """
    healthy = Host(
        id="host-healthy",
        name="Healthy Host",
        url="http://healthy-host:8000",
        api_key="healthy-key",
        status=HostStatus.ONLINE,
    )
    dead = Host(
        id="host-dead",
        name="Dead Host",
        url="http://dead-host:8000",
        api_key="dead-key",
        status=HostStatus.ONLINE,
    )
    previous = {
        "model-healthy": [
            RegistryEntry(
                host_id="host-healthy",
                instance_id="inst-healthy",
                url="http://healthy-host:3500",
                api_key="key",
                model_alias="model-healthy",
            )
        ],
        "model-dead": [
            RegistryEntry(
                host_id="host-dead",
                instance_id="inst-dead",
                url="http://dead-host:3500",
                api_key="key",
                model_alias="model-dead",
            )
        ],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {
            "http://healthy-host:8000/instances": _Response(200, []),
            "http://dead-host:8000/instances": _Response(503),
        }
    )

    with (
        patch(
            "app.gateway.host_db.get_all_hosts",
            AsyncMock(return_value=[healthy, dead]),
        ),
        patch("app.gateway.host_db.update_host_status", AsyncMock()),
        patch(
            "app.socketio_app.host_handlers.is_host_connected",
            AsyncMock(return_value=False),
        ),
        patch(
            "app.gateway.host_store.get_disconnect_time", AsyncMock(return_value=None)
        ),
        patch("app.gateway.host_store.get_host_instances", AsyncMock(return_value=[])),
        patch("app.gateway.host_store.set_host_instances", AsyncMock()),
        patch(
            "app.gateway.registry_store.get_registry", AsyncMock(return_value=previous)
        ),
        patch("app.gateway.registry_store.set_registry", AsyncMock()) as set_registry,
    ):
        await gateway.refresh_model_registry()

    registry = set_registry.await_args.args[0]
    assert "model-healthy" not in registry
    assert [e.instance_id for e in registry["model-dead"]] == ["inst-dead"]


@pytest.mark.anyio
async def test_refresh_does_not_duplicate_carried_forward_entry(host):
    """A host that fails over to its Redis cache keeps exactly one entry.

    The cache fallback re-emits the instance *and* the host is marked failed,
    so a carry-forward that ignored ``(host_id, instance_id)`` identity would
    register the same upstream twice and skew load balancing.
    """
    cached = [
        {
            "id": "inst-1",
            "alias": "model-a",
            "status": "running",
            "port": 3500,
            "backend_type": "llamacpp",
            "api_key": "key",
        }
    ]
    previous = {
        "model-a": [
            RegistryEntry(
                host_id="host-1",
                instance_id="inst-1",
                url="http://test-host:3500",
                api_key="key",
                model_alias="model-a",
            )
        ]
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _RaisingSession()

    with (
        patch("app.gateway.host_db.get_all_hosts", AsyncMock(return_value=[host])),
        patch("app.gateway.host_db.update_host_status", AsyncMock()),
        patch(
            "app.socketio_app.host_handlers.is_host_connected",
            AsyncMock(return_value=False),
        ),
        patch(
            "app.gateway.host_store.get_disconnect_time", AsyncMock(return_value=None)
        ),
        patch(
            "app.socketio_app.host_handlers.get_host_instances",
            AsyncMock(return_value=cached),
        ),
        patch(
            "app.gateway.registry_store.get_registry", AsyncMock(return_value=previous)
        ),
        patch("app.gateway.registry_store.set_registry", AsyncMock()) as set_registry,
    ):
        await gateway.refresh_model_registry()

    registry = set_registry.await_args.args[0]
    assert [e.instance_id for e in registry["model-a"]] == ["inst-1"]


@pytest.mark.anyio
async def test_http_registry_preserves_llamacpp_context_size(host):
    instances = [
        {
            "id": "inst-1",
            "status": "running",
            "port": 3500,
            "supported_endpoints": ["/v1/chat/completions", "/v1/models"],
            "config": {
                "alias": "qwen3.6:35b",
                "api_key": "instance-api-key",
                "backend_type": "llamacpp",
                "ctx_size": 40960,
            },
        }
    ]

    gateway = OpenAIGateway()
    gateway._poll_session = _Session(_Response(200, instances))

    with (
        patch("app.gateway.host_db.get_all_hosts", AsyncMock(return_value=[host])),
        patch("app.gateway.host_db.update_host_status", AsyncMock()),
        patch(
            "app.socketio_app.host_handlers.is_host_connected",
            AsyncMock(return_value=False),
        ),
        patch(
            "app.gateway.host_store.get_disconnect_time",
            AsyncMock(return_value=None),
        ),
        patch("app.gateway.host_store.get_host_instances", AsyncMock(return_value=[])),
        patch("app.gateway.host_store.set_host_instances", AsyncMock()),
        patch("app.gateway.registry_store.set_registry", AsyncMock()) as set_registry,
    ):
        await gateway.refresh_model_registry()

    registry = set_registry.await_args.args[0]
    assert registry["qwen3.6:35b"][0].context_size == 40960


@pytest.mark.anyio
async def test_models_response_overrides_llamacpp_context_metadata(host):
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="qwen3.6:35b",
        context_size=40960,
    )
    upstream_models = {
        "models": [
            {
                "name": "qwen3.6:35b",
                "model": "qwen3.6:35b",
                "details": {"format": "gguf"},
                "capabilities": ["completion"],
            }
        ],
        "data": [
            {
                "id": "qwen3.6:35b",
                "object": "model",
                "owned_by": "llamacpp",
                "meta": {"n_ctx_train": 262144, "n_params": 34660610688},
            }
        ],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"qwen3.6:35b": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert result["data"][0]["meta"]["n_ctx_train"] == 40960
    assert result["data"][0]["meta"]["ctx_size"] == 40960
    assert result["data"][0]["capabilities"] == ["completion"]
    assert result["models"][0]["details"]["context_length"] == 40960


@pytest.mark.anyio
async def test_models_response_fetches_missing_context_size(host):
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="qwen3.6:35b",
    )
    upstream_models = {
        "models": [],
        "data": [
            {
                "id": "qwen3.6:35b",
                "object": "model",
                "owned_by": "llamacpp",
                "meta": {"n_ctx_train": 262144},
            }
        ],
    }
    instance_details = {
        "id": "inst-1",
        "config": {"backend_type": "llamacpp", "ctx_size": 40960},
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {
            "http://test-host:3500/v1/models": _Response(200, upstream_models),
            "http://test-host:8000/instances/inst-1": _Response(200, instance_details),
        }
    )

    with (
        patch(
            "app.gateway.registry_store.get_registry",
            AsyncMock(return_value={"qwen3.6:35b": [registry_entry]}),
        ),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=host)),
    ):
        result = await gateway.get_available_models()

    assert result["data"][0]["meta"]["n_ctx_train"] == 40960


@pytest.mark.anyio
async def test_models_response_stamps_host_capabilities_when_upstream_has_none():
    """SGLang upstreams advertise no capabilities — the host-derived ones win."""
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="qwen3.6:35b",
        backend_type="sglang",
        capabilities=["completion", "multimodal"],
    )
    upstream_models = {
        "models": [],
        "data": [
            {
                "id": "qwen3.6-35b",
                "object": "model",
                "owned_by": "sglang",
                "max_model_len": 262144,
            }
        ],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"qwen3.6:35b": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert result["data"][0]["capabilities"] == ["completion", "multimodal"]


@pytest.mark.anyio
async def test_models_response_prefers_upstream_capabilities_over_host_ones():
    """llama.cpp advertises its own capabilities — upstream truth wins."""
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="qwen3.8:27b",
        capabilities=["completion", "multimodal"],
    )
    upstream_models = {
        "models": [
            {
                "name": "qwen3.8:27b",
                "model": "qwen3.8:27b",
                "capabilities": ["completion"],
            }
        ],
        "data": [
            {
                "id": "qwen3.8:27b",
                "object": "model",
                "owned_by": "llamacpp",
            }
        ],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"qwen3.8:27b": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert result["models"][0]["capabilities"] == ["completion"]
    assert result["data"][0]["capabilities"] == ["completion"]


@pytest.mark.parametrize(
    ("host_caps", "expected"),
    [
        (["decision"], ["decision"]),
        (["decision", "multimodal"], ["decision", "multimodal"]),
    ],
)
@pytest.mark.anyio
async def test_models_response_llama_decision_overrides_upstream_chat_capabilities(
    host_caps, expected
):
    """llama-server advertises chat capabilities even for decision GGUFs."""
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="decision-llama",
        backend_type="llamacpp",
        capabilities=host_caps,
    )
    upstream_models = {
        "models": [
            {
                "name": "decision-llama",
                "model": "decision-llama",
                "capabilities": ["completion", "multimodal"],
            }
        ],
        "data": [
            {
                "id": "decision-llama",
                "object": "model",
                "owned_by": "llamacpp",
            }
        ],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"decision-llama": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert result["models"][0]["capabilities"] == expected
    assert result["data"][0]["capabilities"] == expected


@pytest.mark.anyio
async def test_models_response_llama_without_host_capabilities_keeps_upstream():
    """A legacy host without capabilities cannot identify a decision GGUF."""
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="decision-llama",
        backend_type="llamacpp",
    )
    upstream_models = {
        "models": [
            {
                "name": "decision-llama",
                "model": "decision-llama",
                "capabilities": ["completion", "multimodal"],
            }
        ],
        "data": [
            {
                "id": "decision-llama",
                "object": "model",
                "owned_by": "llamacpp",
            }
        ],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"decision-llama": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert result["models"][0]["capabilities"] == ["completion", "multimodal"]
    assert result["data"][0]["capabilities"] == ["completion", "multimodal"]


@pytest.mark.anyio
async def test_models_response_leaves_capabilities_absent_when_nobody_reports_them():
    """Non-decision llama.cpp entries must not be mislabeled as completion."""
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="embedding-model",
        backend_type="llamacpp",
    )
    upstream_models = {
        "models": [{"name": "embedding-model", "model": "embedding-model"}],
        "data": [{"id": "embedding-model", "object": "model", "owned_by": "llamacpp"}],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"embedding-model": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert "capabilities" not in result["models"][0]
    assert "capabilities" not in result["data"][0]


@pytest.mark.anyio
async def test_models_response_hf_decision_keeps_upstream_multimodal_capability():
    """hf_server knows whether the loaded processor can accept images."""
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="decision-hf",
        backend_type="huggingface_decision",
        capabilities=["decision"],
    )
    upstream_models = {
        "models": [
            {
                "name": "decision-hf",
                "model": "decision-hf",
                "capabilities": ["decision", "multimodal"],
            }
        ],
        "data": [
            {
                "id": "decision-hf",
                "object": "model",
                "owned_by": "huggingface",
                "capabilities": ["decision", "multimodal"],
            }
        ],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"decision-hf": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert result["models"][0]["capabilities"] == ["decision", "multimodal"]
    assert result["data"][0]["capabilities"] == ["decision", "multimodal"]


def test_fallback_capabilities_advertise_decision():
    assert OpenAIGateway._fallback_capabilities("huggingface_decision") == ["decision"]


@pytest.mark.parametrize(
    ("advertised", "expected"),
    [
        (None, ["decision"]),
        (["decision", "multimodal"], ["decision", "multimodal"]),
    ],
)
def test_alias_fallback_decision_metadata_and_capabilities(advertised, expected):
    gateway = OpenAIGateway()
    entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="decision-demo",
        backend_type="huggingface_decision",
        capabilities=advertised,
    )

    data, ollama = gateway._alias_fallback("decision-demo", entry, None)

    assert data["decision-demo"]["capabilities"] == expected
    fallback = ollama["decision-demo"]
    assert fallback["name"] == "decision-demo"
    assert fallback["description"] == ""
    assert fallback["release_date"] == ""
    assert fallback["capabilities"] == expected


@pytest.mark.anyio
async def test_models_response_stamps_typesafe_metadata_on_probed_entries():
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="decision-demo",
        backend_type="huggingface_decision",
        capabilities=["decision", "multimodal"],
    )
    upstream_models = {
        "models": [
            {
                "name": "decision-demo",
                "model": "decision-demo",
                "description": "Tone decisions",
                "capabilities": ["decision"],
            },
            {
                "model": "decision-derived",
                "description": None,
                "capabilities": ["decision"],
            },
            {
                "name": "decision-dated",
                "description": "Released",
                "release_date": "2026-11-01",
                "capabilities": ["decision", "multimodal"],
            },
            {
                "name": "decision-sanitized",
                "description": 123,
                "release_date": ["2026-11-01"],
                "capabilities": ["decision"],
            },
        ],
        "data": [],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"decision-demo": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert [model["name"] for model in result["models"]] == [
        "decision-demo",
        "decision-derived",
        "decision-dated",
        "decision-sanitized",
    ]
    by_name = {model["name"]: model for model in result["models"]}
    assert by_name["decision-demo"]["description"] == "Tone decisions"
    assert by_name["decision-demo"]["release_date"] == ""
    assert by_name["decision-demo"]["capabilities"] == ["decision"]
    assert by_name["decision-derived"]["description"] == ""
    assert by_name["decision-derived"]["release_date"] == ""
    assert by_name["decision-dated"]["description"] == "Released"
    assert by_name["decision-dated"]["release_date"] == "2026-11-01"
    assert by_name["decision-sanitized"]["description"] == ""
    assert by_name["decision-sanitized"]["release_date"] == ""


def test_stamp_model_metadata_coerces_a_non_string_fallback_name():
    stamped = OpenAIGateway._stamp_model_metadata({"name": 7}, cast(Any, 7))

    assert stamped["name"] == ""
    assert stamped["description"] == ""
    assert stamped["release_date"] == ""


def test_stamp_model_metadata_uses_a_string_model_name_over_the_fallback():
    stamped = OpenAIGateway._stamp_model_metadata(
        {"name": ["bad"], "model": "decision-from-model"}, "fallback"
    )

    assert stamped["name"] == "decision-from-model"


@pytest.mark.anyio
async def test_models_response_skips_entries_with_malformed_names():
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="decision-demo",
        backend_type="huggingface_decision",
        capabilities=["decision", "multimodal"],
    )
    upstream_models = {
        "models": [
            {"name": 7, "description": "integer name"},
            {"name": ["unhashable"], "description": "list name"},
            {
                "name": 42,
                "model": "decision-from-model",
                "description": "invalid name with a valid model",
            },
            {"name": "", "model": "", "description": "empty names"},
            {"name": "decision-valid", "description": "valid"},
        ],
        "data": [
            {"id": "decision-valid", "object": "model"},
            {"id": "decision-from-model", "object": "model"},
        ],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"decision-demo": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert [model["name"] for model in result["models"]] == [
        "decision-from-model",
        "decision-valid",
    ]
    assert all(isinstance(model["name"], str) for model in result["models"])
    by_name = {model["name"]: model for model in result["models"]}
    assert by_name["decision-from-model"]["description"] == (
        "invalid name with a valid model"
    )
    assert by_name["decision-from-model"]["release_date"] == ""
    assert by_name["decision-from-model"]["capabilities"] == [
        "decision",
        "multimodal",
    ]
    assert [model["id"] for model in result["data"]] == [
        "decision-valid",
        "decision-from-model",
    ]


@pytest.mark.parametrize(
    ("advertised", "expected"),
    [
        (None, ["decision"]),
        (["decision", "multimodal"], ["decision", "multimodal"]),
    ],
)
@pytest.mark.anyio
async def test_models_response_stamps_effective_capabilities_when_upstream_omits_them(
    advertised, expected
):
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="decision-demo",
        backend_type="huggingface_decision",
        capabilities=advertised,
    )
    upstream_models = {
        "models": [
            {"name": "decision-demo", "description": "No capabilities field"},
            {"name": "decision-empty", "capabilities": []},
        ],
        "data": [
            {"id": "decision-demo", "object": "model"},
            {"id": "decision-empty", "object": "model", "capabilities": []},
            {
                "id": "decision-explicit",
                "object": "model",
                "capabilities": ["decision"],
            },
        ],
    }

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"decision-demo": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert [model["capabilities"] for model in result["models"]] == [
        expected,
        expected,
    ]
    by_id = {model["id"]: model for model in result["data"]}
    assert by_id["decision-demo"]["capabilities"] == expected
    assert by_id["decision-empty"]["capabilities"] == expected
    assert by_id["decision-explicit"]["capabilities"] == ["decision"]


@pytest.mark.anyio
async def test_models_response_decision_fallback_uses_the_shared_capabilities_helper(
    monkeypatch,
):
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="decision-demo",
        backend_type="huggingface_decision",
    )
    upstream_models = {
        "models": [{"name": "decision-demo"}],
        "data": [{"id": "decision-demo", "object": "model"}],
    }
    calls: list[str] = []
    real = OpenAIGateway._fallback_capabilities

    def _recording_fallback(backend_type: str) -> list[str]:
        calls.append(backend_type)
        return real(backend_type)

    monkeypatch.setattr(
        OpenAIGateway, "_fallback_capabilities", staticmethod(_recording_fallback)
    )

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"decision-demo": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert calls == ["huggingface_decision"]
    assert result["models"][0]["capabilities"] == ["decision"]
    assert result["data"][0]["capabilities"] == ["decision"]


@pytest.mark.anyio
async def test_models_response_non_decision_fallback_skips_the_capabilities_helper(
    monkeypatch,
):
    registry_entry = RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="chat-model",
        backend_type="sglang",
    )
    upstream_models = {
        "models": [{"name": "chat-model"}],
        "data": [{"id": "chat-model", "object": "model"}],
    }
    calls: list[str] = []

    def _recording_fallback(backend_type: str) -> list[str]:
        calls.append(backend_type)
        return ["completion"]

    monkeypatch.setattr(
        OpenAIGateway, "_fallback_capabilities", staticmethod(_recording_fallback)
    )

    gateway = OpenAIGateway()
    gateway._poll_session = _URLSession(
        {"http://test-host:3500/v1/models": _Response(200, upstream_models)}
    )

    with patch(
        "app.gateway.registry_store.get_registry",
        AsyncMock(return_value={"chat-model": [registry_entry]}),
    ):
        result = await gateway.get_available_models()

    assert calls == []
    assert "capabilities" not in result["models"][0]
    assert "capabilities" not in result["data"][0]


def test_ws_instance_payload_carries_capabilities():
    entry = RegistryEntry.from_ws_instance(
        host_id="host-1",
        host_url="http://test-host:8000",
        host_api_key="k",
        instance={
            "id": "inst-1",
            "alias": "qwen3.6:35b",
            "backend_type": "sglang",
            "capabilities": ["completion", "multimodal"],
            "port": 3500,
        },
    )

    assert entry.capabilities == ["completion", "multimodal"]


def test_http_instance_payload_carries_capabilities():
    entry = RegistryEntry.from_http_instance(
        host_id="host-1",
        host_url="http://test-host:8000",
        host_api_key="k",
        instance={
            "id": "inst-1",
            "port": 3500,
            "capabilities": ["completion", "multimodal"],
            "config": {
                "alias": "qwen3.6:35b",
                "backend_type": "sglang",
            },
        },
    )

    assert entry.capabilities == ["completion", "multimodal"]


def test_http_poll_cache_keeps_capabilities_for_the_ws_shape():
    """The cache re-seeded from polling is read back through
    from_ws_instance, so dropping it there would strand the advertisement."""
    cached = OpenAIGateway._ws_cache_from_http_instances(
        [
            {
                "id": "inst-1",
                "port": 3500,
                "capabilities": ["completion", "multimodal"],
                "config": {"alias": "qwen3.6:35b", "backend_type": "sglang"},
            }
        ]
    )

    assert cached[0]["capabilities"] == ["completion", "multimodal"]


def test_an_older_host_leaves_capabilities_unset():
    entry = RegistryEntry.from_ws_instance(
        host_id="host-1",
        host_url="http://test-host:8000",
        host_api_key="k",
        instance={"id": "inst-1", "alias": "qwen3.6:35b", "port": 3500},
    )

    assert entry.capabilities is None


class TestRegistryApiKey:
    """HTTP-poll entries must carry the host key — solar-host strips api_key."""

    def test_http_instance_without_config_key_uses_host_key(self):
        entry = RegistryEntry.from_http_instance(
            host_id="host-1",
            host_url="http://test-host:8000",
            host_api_key="host-api-key",
            instance={
                "id": "inst-1",
                "status": "running",
                "port": 3500,
                "config": {"alias": "model-a", "backend_type": "llamacpp"},
            },
        )

        assert entry.api_key == "host-api-key"

    def test_http_instance_with_config_key_keeps_it(self):
        """Fallback semantics: a legacy config key still wins if present."""
        entry = RegistryEntry.from_http_instance(
            host_id="host-1",
            host_url="http://test-host:8000",
            host_api_key="host-api-key",
            instance={
                "id": "inst-1",
                "status": "running",
                "port": 3500,
                "config": {
                    "alias": "model-a",
                    "backend_type": "llamacpp",
                    "api_key": "instance-api-key",
                },
            },
        )

        assert entry.api_key == "instance-api-key"


@pytest.mark.anyio
async def test_refresh_http_poll_entries_carry_host_api_key(host):
    """After a Redis restart hosts look disconnected; the HTTP-poll rebuild
    must stamp entries with the host key, not an empty config key."""
    instances = [
        {
            "id": "inst-1",
            "status": "running",
            "port": 3500,
            "supported_endpoints": ["/v1/chat/completions", "/v1/models"],
            "config": {"alias": "model-a", "backend_type": "llamacpp"},
        }
    ]

    gateway = OpenAIGateway()
    gateway._poll_session = _Session(_Response(200, instances))

    with (
        patch("app.gateway.host_db.get_all_hosts", AsyncMock(return_value=[host])),
        patch("app.gateway.host_db.update_host_status", AsyncMock()),
        patch(
            "app.socketio_app.host_handlers.is_host_connected",
            AsyncMock(return_value=False),
        ),
        patch(
            "app.socketio_app.host_handlers.get_host_instances",
            AsyncMock(return_value=[]),
        ),
        patch(
            "app.gateway.host_store.get_disconnect_time", AsyncMock(return_value=None)
        ),
        patch("app.gateway.host_store.get_host_instances", AsyncMock(return_value=[])),
        patch("app.gateway.host_store.set_host_instances", AsyncMock()),
        # Previous registry carried forward when polling fails — with the
        # incident's empty-key entry, so a reverted call site fails the
        # assertion below instead of an unrelated Redis error.
        patch(
            "app.gateway.registry_store.get_registry",
            AsyncMock(
                return_value={
                    "model-a": [
                        RegistryEntry(
                            host_id="host-1",
                            instance_id="inst-1",
                            url="http://test-host:3500",
                            api_key="",
                            model_alias="model-a",
                        )
                    ]
                }
            ),
        ),
        patch("app.gateway.registry_store.set_registry", AsyncMock()) as set_registry,
    ):
        await gateway.refresh_model_registry()

    registry = set_registry.await_args.args[0]
    assert registry["model-a"][0].api_key == "host-api-key"
