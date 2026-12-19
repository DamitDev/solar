"""System One request translation for llama.cpp decision targets."""

import copy
from unittest.mock import AsyncMock, patch

import pytest

from app.gateway import OpenAIGateway, SystemOneAssetConflictError
from app.models import Host, HostStatus, RegistryEntry

ALIAS = "decision:demo"
REF_A = "asset-a"
REF_B = "asset-b"
ASSETS = {
    REF_B: {"type": "image", "format": "jpeg", "data_base64": "YmJm"},
    REF_A: {"type": "image", "format": "png", "data_base64": "YWFh"},
}
IMAGES = [
    "data:image/jpeg;base64,YmJm",
    "data:image/png;base64,YWFh",
]


def _entry(**overrides) -> RegistryEntry:
    return RegistryEntry(
        **{
            "host_id": "host-1",
            "instance_id": "inst-1",
            "url": "http://test-host:3500",
            "api_key": "instance-api-key",
            "model_alias": ALIAS,
            "backend_type": "llamacpp",
            "served_model_name": ALIAS,
            **overrides,
        }
    )


def _payload(**overrides):
    return {
        "model": ALIAS,
        "state": f"Compare {REF_B} with {REF_A}.",
        "questions": {"tone": {"type": "noul", "instructions": "Is it calm?"}},
        "assets": {ref: dict(asset) for ref, asset in ASSETS.items()},
        **overrides,
    }


class _Response:
    def __init__(self, status: int, payload=None):
        self.status = status
        self._payload = payload
        self.headers = {}

    async def json(self):
        return self._payload

    async def text(self):
        return ""


async def _stream_lines():
    yield b"data: {}\n"
    yield b"\n"


class _StreamResponse:
    status = 200

    def __init__(self):
        self.content = _stream_lines()


class _RequestContext:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *args):
        return False


class _RecordingSession:
    closed = False

    def __init__(self, response):
        self._response = response
        self.posted: dict = {}

    def post(self, url, *args, **kwargs):
        self.posted = kwargs.get("json") or {}
        return _RequestContext(self._response)


class _SequencedSession:
    closed = False

    def __init__(self, responses):
        self._responses = list(responses)
        self.posted: list[dict] = []

    def post(self, url, *args, **kwargs):
        self.posted.append(kwargs.get("json") or {})
        return _RequestContext(self._responses.pop(0))


def _host() -> Host:
    return Host(
        id="host-1",
        name="Test Host",
        url="http://test-host:8000",
        api_key="host-api-key",
        status=HostStatus.ONLINE,
    )


def test_llamacpp_assets_become_images_in_request_order():
    data = _payload()

    body, injected = OpenAIGateway._upstream_body(
        _entry(), data, endpoint="/v1/systemone"
    )

    assert injected is False
    assert "assets" not in body
    assert body["images"] == IMAGES
    assert body["state"] == "Compare [image 1] with [image 2]."
    assert data["assets"][REF_B]["data_base64"] == "YmJm"
    assert data["state"] == f"Compare {REF_B} with {REF_A}."


@pytest.mark.parametrize(
    ("refs", "state", "expected"),
    [
        (
            {"asset-a": "png", "a": "jpeg"},
            "asset-a then a",
            "[image 1] then [image 2]",
        ),
        (
            {"asset-a": "png", "image": "jpeg"},
            "asset-a then image",
            "[image 1] then [image 2]",
        ),
        (
            {"asset": "png", "asset-a": "jpeg"},
            "asset then asset-a",
            "[image 1] then [image 2]",
        ),
        (
            {"1": "png", "asset-a": "jpeg"},
            "asset-a and 1",
            "[image 2] and [image 1]",
        ),
    ],
)
def test_llamacpp_reference_substitution_does_not_rescan_markers(refs, state, expected):
    assets = {
        ref: {"type": "image", "format": fmt, "data_base64": "AQ=="}
        for ref, fmt in refs.items()
    }
    data = {
        "model": ALIAS,
        "state": state,
        "questions": {"tone": {"type": "noul"}},
        "assets": assets,
    }

    body, _ = OpenAIGateway._upstream_body(_entry(), data, endpoint="/v1/systemone")

    assert body["state"] == expected
    assert len(body["images"]) == len(refs)


def test_llamacpp_placeholders_recurse_but_never_touch_object_keys():
    state = {
        REF_B: f"field {REF_B}",
        "nested": [
            f"{REF_A} and {REF_B}",
            {REF_A: f"inner {REF_A}", "plain": 5},
        ],
    }
    questions = {
        REF_A: {
            "type": "choice",
            "instructions": {
                REF_B: f"look at {REF_B}",
                "parts": [f"see {REF_A}", {"deep": f"{REF_B}"}],
            },
            "criteria": {
                REF_B: f"option {REF_B}",
                "plain": None,
                "nested": [f"{REF_A}", {"x": f"{REF_B}"}],
            },
        },
        "score_q": {
            "type": "score",
            "instructions": f"score {REF_A} then {REF_B}",
            "criteria": [f"low {REF_A}", f"high {REF_B}"],
        },
        "noul_q": {
            "type": "noul",
            "instructions": f"is {REF_B} visible?",
            "criteria": {"true": f"{REF_B} yes", "false": f"{REF_A} no"},
        },
    }
    data = _payload(
        state=state,
        questions=questions,
        metadata={REF_B: f"extension {REF_B}"},
    )
    before = copy.deepcopy(data)

    body, _ = OpenAIGateway._upstream_body(_entry(), data, endpoint="/v1/systemone")

    assert data == before
    assert body["metadata"] == {REF_B: f"extension {REF_B}"}
    rewritten_state = body["state"]
    assert list(rewritten_state) == [REF_B, "nested"]
    assert rewritten_state[REF_B] == "field [image 1]"
    nested = rewritten_state["nested"]
    assert nested[0] == "[image 2] and [image 1]"
    assert list(nested[1]) == [REF_A, "plain"]
    assert nested[1][REF_A] == "inner [image 2]"
    assert nested[1]["plain"] == 5

    rewritten_questions = body["questions"]
    assert list(rewritten_questions) == [REF_A, "score_q", "noul_q"]
    choice = rewritten_questions[REF_A]
    assert list(choice["instructions"]) == [REF_B, "parts"]
    assert choice["instructions"][REF_B] == "look at [image 1]"
    assert choice["instructions"]["parts"][0] == "see [image 2]"
    assert choice["instructions"]["parts"][1] == {"deep": "[image 1]"}
    assert list(choice["criteria"]) == [REF_B, "plain", "nested"]
    assert choice["criteria"][REF_B] == "option [image 1]"
    assert choice["criteria"]["plain"] is None
    assert choice["criteria"]["nested"][0] == "[image 2]"
    assert choice["criteria"]["nested"][1] == {"x": "[image 1]"}
    assert choice["type"] == "choice"

    score = rewritten_questions["score_q"]
    assert score["instructions"] == "score [image 2] then [image 1]"
    assert score["criteria"] == ["low [image 2]", "high [image 1]"]
    noul = rewritten_questions["noul_q"]
    assert noul["instructions"] == "is [image 1] visible?"
    assert noul["criteria"] == {"true": "[image 1] yes", "false": "[image 2] no"}


@pytest.mark.parametrize(
    "assets",
    [
        {"bad": {"type": "image", "format": "png"}},
        {"bad": {"type": "image", "format": "png", "data_base64": ""}},
        {"bad": {"type": "audio", "format": "wav", "data_base64": "AQ=="}},
        {"bad": {"type": "image", "format": "gif", "data_base64": "AQ=="}},
        {
            "good": {"type": "image", "format": "png", "data_base64": "AQ=="},
            "bad": {"type": "image", "format": "png"},
        },
    ],
)
def test_llamacpp_malformed_assets_are_rejected(assets):
    data = _payload(assets=assets)

    with pytest.raises(SystemOneAssetConflictError):
        OpenAIGateway._upstream_body(_entry(), data, endpoint="/v1/systemone")


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        ("PNG", "data:image/png;base64,AQ=="),
        (" jpeg ", "data:image/jpeg;base64,AQ=="),
        ("JPG", "data:image/jpeg;base64,AQ=="),
    ],
)
def test_llamacpp_asset_format_is_normalized_in_the_data_url(fmt, expected):
    data = _payload(
        assets={REF_A: {"type": "image", "format": fmt, "data_base64": "AQ=="}}
    )

    body, _ = OpenAIGateway._upstream_body(_entry(), data, endpoint="/v1/systemone")

    assert body["images"] == [expected]


def test_llamacpp_deeply_nested_state_is_translated_without_recursion_error():
    depth = 1200
    nested = REF_A
    for _ in range(depth):
        nested = {"x": [nested]}
    data = {
        "model": ALIAS,
        "state": nested,
        "questions": {"tone": {"type": "noul"}},
        "assets": {REF_A: {"type": "image", "format": "png", "data_base64": "AQ=="}},
    }

    body, _ = OpenAIGateway._upstream_body(_entry(), data, endpoint="/v1/systemone")

    current = body["state"]
    for _ in range(depth):
        current = current["x"][0]
    assert current == "[image 1]"
    original = data["state"]
    for _ in range(depth):
        original = original["x"][0]
    assert original == REF_A


def test_llamacpp_native_media_fields_pass_through_untouched():
    data = _payload(
        files=["data:image/png;base64,native-file"],
        images=["data:image/jpeg;base64,native-image"],
        audio=["data:audio/wav;base64,native-audio"],
    )
    data.pop("assets")

    body, _ = OpenAIGateway._upstream_body(_entry(), data, endpoint="/v1/systemone")

    assert body is data
    assert body["files"] == ["data:image/png;base64,native-file"]
    assert body["images"] == ["data:image/jpeg;base64,native-image"]
    assert body["audio"] == ["data:audio/wav;base64,native-audio"]
    assert "assets" not in body


@pytest.mark.parametrize(
    ("native_field", "native_value"),
    [
        ("files", ["data:image/png;base64,native-file"]),
        ("images", ["data:image/jpeg;base64,native-image"]),
        ("audio", ["data:audio/wav;base64,native-audio"]),
    ],
)
def test_llamacpp_assets_conflicting_with_a_native_media_field_are_rejected(
    native_field, native_value
):
    data = _payload(**{native_field: native_value})

    with pytest.raises(SystemOneAssetConflictError):
        OpenAIGateway._upstream_body(_entry(), data, endpoint="/v1/systemone")


@pytest.mark.parametrize("native_field", ["files", "images", "audio"])
def test_llamacpp_empty_native_media_fields_do_not_conflict_with_assets(
    native_field,
):
    data = _payload(**{native_field: []})

    body, _ = OpenAIGateway._upstream_body(_entry(), data, endpoint="/v1/systemone")

    assert "assets" not in body
    assert body["images"] == IMAGES


def test_huggingface_decision_receives_assets_as_is():
    data = _payload()
    entry = _entry(backend_type="huggingface_decision")

    body, injected = OpenAIGateway._upstream_body(entry, data, endpoint="/v1/systemone")

    assert injected is False
    assert body is data
    assert body["assets"] == data["assets"]
    assert "images" not in body
    assert "files" not in body
    assert body["state"] == f"Compare {REF_B} with {REF_A}."


@pytest.mark.parametrize("endpoint", [None, "/v1/classify", "/v1/chat/completions"])
def test_other_endpoints_do_not_translate_assets(endpoint):
    data = _payload()

    body, _ = OpenAIGateway._upstream_body(_entry(), data, endpoint=endpoint)

    assert body is data
    assert body["assets"] == data["assets"]
    assert "images" not in body


@pytest.mark.anyio
async def test_route_request_posts_the_translated_llamacpp_body():
    gateway = OpenAIGateway()
    response_payload = {
        "model": ALIAS,
        "answers": {"tone": {"type": "noul", "noul": 0.8}},
        "usage": {"input_tokens": 12, "output_tokens": 0},
    }
    session = _RecordingSession(_Response(200, response_payload))
    gateway.session = session  # type: ignore[assignment]

    with (
        patch.object(gateway, "_ensure_session", AsyncMock()),
        patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(
            gateway, "_find_instance_or_retry", AsyncMock(return_value=_entry())
        ),
        patch.object(gateway, "_emit_success", AsyncMock()),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=_host())),
        patch("app.gateway.health_store.mark_healthy", AsyncMock()),
        patch("app.gateway.routing_store", AsyncMock()),
    ):
        result = await gateway.route_request(
            model=ALIAS,
            endpoint="/v1/systemone",
            data=_payload(),
            required_endpoint="/v1/systemone",
        )

    assert result == response_payload
    assert "assets" not in session.posted
    assert session.posted["images"] == IMAGES
    assert session.posted["state"] == "Compare [image 1] with [image 2]."


@pytest.mark.anyio
async def test_route_request_retries_against_another_target_from_the_original_body():
    gateway = OpenAIGateway()
    response_payload = {
        "model": ALIAS,
        "answers": {"tone": {"type": "noul", "noul": 0.8}},
        "usage": {"input_tokens": 12, "output_tokens": 0},
    }
    session = _SequencedSession([_Response(502), _Response(200, response_payload)])
    gateway.session = session  # type: ignore[assignment]
    payload = _payload()
    before = copy.deepcopy(payload)
    llama_entry = _entry()
    hf_entry = _entry(instance_id="inst-2", backend_type="huggingface_decision")

    with (
        patch.object(gateway, "_ensure_session", AsyncMock()),
        patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(
            gateway,
            "_find_instance_or_retry",
            AsyncMock(side_effect=[llama_entry, hf_entry]),
        ),
        patch.object(gateway, "_emit_success", AsyncMock()),
        patch.object(gateway, "_emit_reroute", AsyncMock()),
        patch.object(gateway, "_emit_error", AsyncMock()),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=_host())),
        patch("app.gateway.health_store.mark_healthy", AsyncMock()),
        patch("app.gateway.health_store.mark_failed", AsyncMock()),
        patch("app.gateway.routing_store", AsyncMock()),
    ):
        result = await gateway.route_request(
            model=ALIAS,
            endpoint="/v1/systemone",
            data=payload,
            required_endpoint="/v1/systemone",
        )

    assert result == response_payload
    assert len(session.posted) == 2
    assert session.posted[0]["images"] == IMAGES
    assert session.posted[0]["state"] == "Compare [image 1] with [image 2]."
    assert "assets" in session.posted[1]
    assert "images" not in session.posted[1]
    assert session.posted[1]["state"] == f"Compare {REF_B} with {REF_A}."
    assert payload == before


@pytest.mark.anyio
async def test_stream_request_posts_the_translated_systemone_body():
    gateway = OpenAIGateway()
    session = _RecordingSession(_StreamResponse())
    gateway.session = session  # type: ignore[assignment]

    with (
        patch.object(gateway, "_ensure_session", AsyncMock()),
        patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(
            gateway, "_find_instance_or_retry", AsyncMock(return_value=_entry())
        ),
        patch.object(gateway, "_fill_usage_gaps", AsyncMock(return_value={})),
        patch.object(gateway, "_emit_success", AsyncMock()),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=_host())),
        patch("app.gateway.health_store.mark_healthy", AsyncMock()),
        patch("app.gateway.routing_store", AsyncMock()),
    ):
        chunks = [
            chunk
            async for chunk in gateway.stream_request(
                model=ALIAS,
                endpoint="/v1/systemone",
                data=_payload(),
                required_endpoint="/v1/systemone",
            )
        ]

    assert chunks == [b"data: {}\n\n"]
    assert "assets" not in session.posted
    assert session.posted["images"] == IMAGES
    assert session.posted["state"] == "Compare [image 1] with [image 2]."
