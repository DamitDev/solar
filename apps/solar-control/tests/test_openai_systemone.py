"""POST /v1/systemone gateway route and contract behaviour."""

import base64
import json
import threading
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.database.endpoints import ApiEndpoint
from app.gateway import (
    UpstreamResponse,
    UpstreamServiceError,
    VirtualModelUnavailableError,
)
from app.models import SystemOneRequest, SystemOneResponse, SystemOneUsage
from app.routes import openai as openai_routes


def _png_bytes(width=512, height=512):
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + width.to_bytes(4, "big")
        + height.to_bytes(4, "big")
        + b"\x08\x06\x00\x00\x00"
        + b"\x00\x00\x00\x00"
    )


def _jpeg_bytes(width=512, height=512):
    app0 = b"\xff\xe0" + (16).to_bytes(2, "big") + b"JFIF\x00" + b"\x00" * 9
    sof = (
        b"\xff\xc0"
        + (17).to_bytes(2, "big")
        + b"\x08"
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + b"\x03"
        + b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    )
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


PNG = _png_bytes()
JPEG = _jpeg_bytes()

ANSWER = {
    "tone": {
        "type": "choice",
        "choice": "calm",
        "confidence": 0.7,
        "probabilities": {"angry": 0.15, "calm": 0.8, "excited": 0.05},
    }
}
SUCCESS = {
    "model": "decision:demo",
    "answers": ANSWER,
    "usage": {"input_tokens": 17, "output_tokens": 0},
}


def _payload(**overrides):
    payload = {
        "model": "decision:demo",
        "state": "The message is calm.",
        "questions": {
            "tone": {
                "type": "choice",
                "instructions": "What is the tone?",
                "criteria": {"calm": "neutral", "angry": "hostile"},
            }
        },
    }
    payload.update(overrides)
    return payload


def _json_request(payload, *, headers=()):
    body = json.dumps(payload).encode()
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/systemone",
        "headers": [(b"content-type", b"application/json"), *headers],
        "client": ("10.42.1.2", 1234),
        "query_string": b"",
    }

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


async def _call(
    payload,
    *,
    result=None,
    side_effect=None,
    headers=(),
    scoped=False,
):
    captured: dict = {}

    async def _route(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        if side_effect is not None:
            raise side_effect
        return result

    request = _json_request(payload, headers=headers)
    if scoped:
        request.state.endpoint_id = "ep-1"
        request.state.api_key_id = "key-1"
        request.state.api_key_name = "key-name"
        request.state.endpoint = ApiEndpoint(
            id="ep-1",
            name="scoped",
            serve_all_models=False,
            model_patterns=["decision:*"],
        )

    with (
        patch.object(
            openai_routes.gateway, "route_request", AsyncMock(side_effect=_route)
        ),
        patch.object(openai_routes, "resolve_client_ip", return_value="203.0.113.5"),
    ):
        response = await openai_routes.systemone(request)
    return response, captured


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(openai_routes.router)
    return app


def test_system_one_models_allow_runtime_extensions():
    payload = _payload(files=[{"data": "aGVsbG8="}], custom_flag=True)
    parsed = SystemOneRequest.model_validate(payload)
    assert parsed.model_dump(exclude_none=True) == payload

    response = SystemOneResponse.model_validate({**SUCCESS, "custom_resp": True})
    assert response.model_dump()["custom_resp"] is True
    usage = SystemOneUsage.model_validate(
        {"input_tokens": 17, "output_tokens": 0, "cached_tokens": 5}
    )
    assert usage.model_dump() == {
        "input_tokens": 17,
        "output_tokens": 0,
        "cached_tokens": 5,
    }
    assert response.usage == SystemOneUsage(input_tokens=17, output_tokens=0)


def test_system_one_request_requires_one_to_sixty_four_questions():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SystemOneRequest.model_validate(_payload(questions={}))
    boundary = {f"q{i}": {"type": "noul"} for i in range(64)}
    parsed = SystemOneRequest.model_validate(_payload(questions=boundary))
    assert len(parsed.questions) == 64
    too_many = {f"q{i}": {"type": "noul"} for i in range(65)}
    with pytest.raises(ValidationError):
        SystemOneRequest.model_validate(_payload(questions=too_many))


@pytest.mark.parametrize("state", [{"message": "Please help."}, ["a", "b"]])
def test_system_one_state_accepts_object_and_array_values(state):
    parsed = SystemOneRequest.model_validate(_payload(state=state))
    assert parsed.model_dump(exclude_none=True)["state"] == state


@pytest.mark.anyio
async def test_a_wrapped_base64_asset_is_accepted_and_forwarded_canonically():
    encoded = base64.b64encode(PNG).decode()
    wrapped = "\r\n".join(encoded[i : i + 16] for i in range(0, len(encoded), 16))
    payload = _payload(
        assets={"img-1": {"type": "image", "format": "png", "data_base64": wrapped}}
    )
    response, captured = await _call(payload, result=SUCCESS)

    assert response is SUCCESS
    assert captured["args"][2]["assets"]["img-1"]["data_base64"] == encoded


@pytest.mark.anyio
async def test_json_request_is_forwarded_with_the_system_one_contract():
    payload = _payload(
        assets={
            "img-1": {
                "type": "image",
                "format": "png",
                "data_base64": base64.b64encode(PNG).decode(),
            }
        },
        custom_extension={"kept": True},
    )
    response, captured = await _call(payload, result=SUCCESS)

    assert response is SUCCESS
    args = captured["args"]
    assert args[0] == "decision:demo"
    assert args[1] == "/v1/systemone"
    assert args[2] == payload
    assert args[3] == "203.0.113.5"
    kwargs = captured["kwargs"]
    assert kwargs["required_endpoint"] == "/v1/systemone"
    assert kwargs["relay_statuses"] == frozenset({400, 422, 501})
    assert "multipart" not in kwargs


@pytest.mark.anyio
async def test_json_request_drops_the_multipart_part_key_from_assets():
    payload = _payload(
        assets={
            "img-1": {
                "type": "image",
                "format": "png",
                "data_base64": base64.b64encode(PNG).decode(),
                "part": "photo-1",
            }
        }
    )
    response, captured = await _call(payload, result=SUCCESS)

    assert response is SUCCESS
    forwarded = captured["args"][2]
    assert "part" not in forwarded["assets"]["img-1"]
    assert forwarded["assets"]["img-1"]["format"] == "png"


@pytest.mark.anyio
async def test_endpoint_scoping_and_key_attribution_are_forwarded():
    _, captured = await _call(_payload(), result=SUCCESS, scoped=True)

    kwargs = captured["kwargs"]
    assert kwargs["endpoint_id"] == "ep-1"
    assert kwargs["model_patterns"] == ["decision:*"]
    assert kwargs["api_key_id"] == "key-1"
    assert kwargs["api_key_name"] == "key-name"


@pytest.mark.anyio
async def test_type_safe_danger_zone_headers_are_accepted_and_ignored():
    response, captured = await _call(
        _payload(),
        result=SUCCESS,
        headers=(
            (b"typesafe-danger-zone-images", b"true"),
            (b"typesafe-danger-zone-long-context", b"true"),
        ),
    )

    assert response is SUCCESS
    assert captured["args"][2] == _payload()
    assert "headers" not in captured["kwargs"]


@pytest.mark.parametrize("status", [400, 422, 501])
@pytest.mark.anyio
async def test_upstream_contract_errors_are_relayed_verbatim(status):
    body = json.dumps(
        {
            "detail": [
                {"loc": ["body", "questions"], "msg": "bad", "type": "value_error"}
            ]
        }
    ).encode()
    response, _ = await _call(
        _payload(),
        result=UpstreamResponse(status, body, "application/json"),
    )

    assert isinstance(response, Response)
    assert response.status_code == status
    assert response.body == body
    assert response.media_type == "application/json"


@pytest.mark.anyio
async def test_a_retryable_upstream_error_is_relayed_with_its_status():
    body = json.dumps({"error": {"message": "overloaded", "code": "timeout"}})
    response, _ = await _call(
        _payload(),
        side_effect=UpstreamServiceError(504, body, "application/json"),
    )

    assert response.status_code == 504
    assert response.body == body.encode()
    assert response.media_type == "application/json"


@pytest.mark.anyio
async def test_an_unknown_model_keeps_the_openai_404():
    with pytest.raises(HTTPException) as excinfo:
        await _call(
            _payload(), side_effect=ValueError("Model 'decision:demo' not found")
        )
    assert excinfo.value.status_code == 404
    assert excinfo.value.detail["code"] == "model_not_found"


@pytest.mark.anyio
async def test_an_unavailable_virtual_model_is_a_503():
    with pytest.raises(HTTPException) as excinfo:
        await _call(
            _payload(),
            side_effect=VirtualModelUnavailableError("decision:demo", {"a": "dead"}),
        )
    assert excinfo.value.status_code == 503
    assert excinfo.value.detail["code"] == "virtual_model_unavailable"


def test_multipart_request_folds_image_parts_into_assets():
    payload = _payload(
        assets={
            "img-1": {"type": "image", "format": "png", "part": "photo-1"},
            "img-2": {"type": "image", "part": "asset-0"},
        },
        custom_extension={"kept": True},
    )
    second_image = _png_bytes(300, 300)
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        patch.object(openai_routes, "resolve_client_ip", return_value="203.0.113.5"),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": json.dumps(payload)},
            files={
                "photo-1": ("image.png", PNG, "image/png"),
                "asset-0": ("asset-0", second_image, "image/png"),
            },
        )

    assert response.status_code == 200
    assert response.json() == SUCCESS
    assert route.await_args is not None
    forwarded = route.await_args.args[2]
    assert forwarded == {
        **payload,
        "assets": {
            "img-1": {
                "type": "image",
                "format": "png",
                "data_base64": base64.b64encode(PNG).decode(),
            },
            "img-2": {
                "type": "image",
                "format": "png",
                "data_base64": base64.b64encode(second_image).decode(),
            },
        },
    }
    assert "part" not in forwarded["assets"]["img-1"]
    assert "part" not in forwarded["assets"]["img-2"]
    assert "multipart" not in route.await_args.kwargs
    assert route.await_args.kwargs["required_endpoint"] == "/v1/systemone"


@pytest.mark.parametrize(
    ("content_type", "image", "expected_format"),
    [
        ("image/jpeg", JPEG, "jpeg"),
        ("application/octet-stream", PNG, "png"),
    ],
)
def test_multipart_derives_a_missing_asset_format(content_type, image, expected_format):
    payload = _payload(
        assets={"img-1": {"type": "image", "part": "asset-0"}},
    )
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": json.dumps(payload)},
            files={"asset-0": ("asset-0", image, content_type)},
        )

    assert response.status_code == 200
    assert route.await_args is not None
    forwarded = route.await_args.args[2]
    assert forwarded["assets"]["img-1"] == {
        "type": "image",
        "format": expected_format,
        "data_base64": base64.b64encode(image).decode(),
    }


@pytest.mark.anyio
async def test_systemone_base64_and_validation_work_runs_in_a_worker_thread():
    payload = _payload(
        assets={"img-1": {"type": "image", "format": "png", "part": "asset-0"}},
    )
    boundary = "systemone-boundary"
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="request"\r\n\r\n',
            json.dumps(payload).encode(),
            b"\r\n",
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="asset-0"; filename="asset-0"\r\n',
            b"Content-Type: image/png\r\n\r\n",
            PNG,
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/systemone",
            "headers": [
                (
                    b"content-type",
                    f"multipart/form-data; boundary={boundary}".encode(),
                )
            ],
            "client": ("10.42.1.2", 1234),
            "query_string": b"",
        },
        receive,
    )

    loop_thread = threading.get_ident()
    encode_threads: list[int] = []
    decode_threads: list[int] = []
    validate_threads: list[int] = []
    real_b64encode = base64.b64encode
    real_b64decode = base64.b64decode
    real_validate = SystemOneRequest.model_validate

    def recording_b64encode(data, *args, **kwargs):
        encode_threads.append(threading.get_ident())
        return real_b64encode(data, *args, **kwargs)

    def recording_b64decode(data, *args, **kwargs):
        decode_threads.append(threading.get_ident())
        return real_b64decode(data, *args, **kwargs)

    def recording_validate(value, *args, **kwargs):
        validate_threads.append(threading.get_ident())
        return real_validate(value, *args, **kwargs)

    with (
        patch.object(base64, "b64encode", side_effect=recording_b64encode),
        patch.object(base64, "b64decode", side_effect=recording_b64decode),
        patch.object(
            SystemOneRequest, "model_validate", side_effect=recording_validate
        ),
    ):
        parsed = await openai_routes._parse_systemone_request(request)

    assert parsed.assets is not None
    assert parsed.assets["img-1"].data_base64 == base64.b64encode(PNG).decode()
    assert len(encode_threads) == 2
    assert len(decode_threads) == 1
    assert len(validate_threads) == 1
    assert loop_thread not in encode_threads
    assert loop_thread not in decode_threads
    assert loop_thread not in validate_threads


def test_multipart_with_a_shared_image_part_is_a_400():
    payload = _payload(
        assets={
            "img-1": {"type": "image", "format": "png", "part": "asset-0"},
            "img-2": {"type": "image", "format": "png", "part": "asset-0"},
        }
    )
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": json.dumps(payload)},
            files={"asset-0": ("asset-0", PNG, "image/png")},
        )

    assert response.status_code == 400
    assert (
        response.json()["detail"]
        == "multipart part 'asset-0' is used by more than one asset"
    )
    assert route.await_count == 0


def test_multipart_request_part_over_one_mib_is_accepted():
    large_state = "x" * (1024 * 1024 + 10)
    payload = _payload(state=large_state)
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": json.dumps(payload)},
            files={"unused": ("unused.bin", b"x", "application/octet-stream")},
        )

    assert response.status_code == 200
    assert route.await_args is not None
    assert route.await_args.args[2]["state"] == large_state


def test_multipart_without_request_part_is_a_400():
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            files={"photo-1": ("image.png", PNG, "image/png")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "multipart field 'request' is required"
    assert route.await_count == 0


def test_multipart_with_a_missing_image_part_is_a_400():
    payload = _payload(
        assets={"img-1": {"type": "image", "format": "png", "part": "photo-1"}}
    )
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": json.dumps(payload)},
            files={"unused": ("unused.bin", b"x", "application/octet-stream")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "multipart part 'photo-1' is missing"
    assert route.await_count == 0


def test_malformed_multipart_junk_is_a_400():
    with TestClient(_app()) as client:
        response = client.post(
            "/v1/systemone",
            content=b"garbage",
            headers={"content-type": "multipart/form-data; boundary=x"},
        )
    assert response.status_code == 400
    assert response.json()["detail"] == "malformed multipart body"


def test_invalid_json_body_is_a_400():
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            content=b"{not json",
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 400
    assert response.json()["detail"] == "invalid JSON body"
    assert route.await_count == 0


def test_route_validation_is_a_422_with_body_prefixed_loc():
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            json={"model": "decision:demo", "state": "The message is calm."},
        )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(
        error["loc"] == ["body", "questions"] and error["type"] == "missing"
        for error in detail
    )
    assert route.await_count == 0


@pytest.mark.parametrize(
    "asset",
    [
        {"type": "image", "format": "png"},
        {"type": "image", "format": "", "data_base64": "AQ=="},
        {"type": "image", "format": "png", "data_base64": ""},
        {"type": "audio", "format": "wav", "data_base64": "AQ=="},
    ],
)
def test_malformed_system_one_assets_are_rejected_with_422(asset):
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            json=_payload(assets={"img-1": asset}),
        )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(error["loc"][:2] == ["body", "assets"] for error in detail)
    assert route.await_count == 0


def test_mixed_valid_and_malformed_assets_are_rejected_with_422():
    route = AsyncMock(return_value=SUCCESS)
    assets = {
        "good": {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(PNG).decode(),
        },
        "bad": {"type": "image", "format": "png"},
    }
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            json=_payload(assets=assets),
        )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(error["loc"][:2] == ["body", "assets"] for error in detail)
    assert route.await_count == 0


@pytest.mark.parametrize(
    "data_base64",
    [
        "http://169.254.169.254/latest/meta-data",
        "/etc/passwd",
        "file:///etc/passwd",
        "data:image/png;base64," + base64.b64encode(PNG).decode(),
        "not base64!",
    ],
)
def test_asset_payloads_cannot_be_urls_paths_or_data_urls(data_base64):
    route = AsyncMock(return_value=SUCCESS)
    payload = _payload(
        assets={
            "img-1": {
                "type": "image",
                "format": "png",
                "data_base64": data_base64,
            }
        }
    )
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post("/v1/systemone", json=payload)

    assert response.status_code == 422
    assert route.await_count == 0


@pytest.mark.parametrize(
    "asset",
    [
        {
            "type": "image",
            "format": "svg",
            "data_base64": base64.b64encode(PNG).decode(),
        },
        {
            "type": "image",
            "format": "wav",
            "data_base64": base64.b64encode(PNG).decode(),
        },
        {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(JPEG).decode(),
        },
        {
            "type": "image",
            "format": "jpeg",
            "data_base64": base64.b64encode(PNG).decode(),
        },
        {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(_png_bytes(279, 512)).decode(),
        },
        {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(_png_bytes(512, 1569)).decode(),
        },
    ],
)
def test_asset_format_magic_and_dimensions_are_validated(asset):
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post("/v1/systemone", json=_payload(assets={"img-1": asset}))

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(error["loc"][:2] == ["body", "assets"] for error in detail)
    assert route.await_count == 0


def test_asset_images_over_16_mib_are_rejected(monkeypatch):
    from app.models import systemone_assets

    monkeypatch.setattr(systemone_assets, "MAX_IMAGE_BYTES", 8)
    route = AsyncMock(return_value=SUCCESS)
    payload = _payload(
        assets={
            "img-1": {
                "type": "image",
                "format": "png",
                "data_base64": base64.b64encode(PNG).decode(),
            }
        }
    )
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post("/v1/systemone", json=payload)

    assert response.status_code == 422
    assert route.await_count == 0


def test_asset_count_is_not_capped_and_reference_keys_must_be_non_empty():
    route = AsyncMock(return_value=SUCCESS)
    valid = {
        "type": "image",
        "format": "png",
        "data_base64": base64.b64encode(PNG).decode(),
    }
    many = {f"img-{i}": valid for i in range(5)}
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post("/v1/systemone", json=_payload(assets=many))
        empty_key = client.post("/v1/systemone", json=_payload(assets={"": valid}))

    assert response.status_code == 200
    assert route.await_args is not None
    assert route.await_args.args[2]["assets"] == many
    assert empty_key.status_code == 422
    assert route.await_count == 1


@pytest.mark.parametrize(
    ("native_field", "native_value"),
    [
        ("files", ["data:image/png;base64,AA=="]),
        ("images", ["data:image/png;base64,AA=="]),
        ("audio", ["data:audio/wav;base64,AA=="]),
    ],
)
def test_native_media_fields_conflicting_with_assets_are_rejected(
    native_field, native_value
):
    route = AsyncMock(return_value=SUCCESS)
    payload = _payload(
        assets={
            "img-1": {
                "type": "image",
                "format": "png",
                "data_base64": base64.b64encode(PNG).decode(),
            }
        },
        **{native_field: native_value},
    )
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post("/v1/systemone", json=payload)

    assert response.status_code == 422
    assert route.await_count == 0


@pytest.mark.parametrize(
    "native_field",
    ["files", "images", "audio"],
)
@pytest.mark.anyio
async def test_empty_native_media_lists_do_not_conflict_with_assets(native_field):
    payload = _payload(
        assets={
            "img-1": {
                "type": "image",
                "format": "png",
                "data_base64": base64.b64encode(PNG).decode(),
            }
        },
        **{native_field: []},
    )
    response, captured = await _call(payload, result=SUCCESS)

    assert response is SUCCESS
    assert captured["args"][2][native_field] == []


def test_validation_errors_do_not_echo_asset_payloads():
    route = AsyncMock(return_value=SUCCESS)
    secret_payload = "SECRET-BASE64-PAYLOAD" + "A" * 500
    payload = _payload(
        assets={
            "img-1": {
                "type": "image",
                "format": "png",
                "data_base64": secret_payload,
            }
        }
    )
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post("/v1/systemone", json=payload)

    assert response.status_code == 422
    assert "SECRET-BASE64-PAYLOAD" not in response.text
    assert route.await_count == 0


def test_multipart_format_prefers_magic_bytes_over_a_mismatched_content_type():
    payload = _payload(
        assets={"img-1": {"type": "image", "part": "asset-0"}},
    )
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": json.dumps(payload)},
            files={"asset-0": ("asset-0", PNG, "image/jpeg")},
        )

    assert response.status_code == 200
    assert route.await_args is not None
    forwarded = route.await_args.args[2]
    assert forwarded["assets"]["img-1"]["format"] == "png"


def test_multipart_invalid_request_json_is_a_400():
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": "{not json"},
            files={"unused": ("unused.bin", b"x", "application/octet-stream")},
        )
    assert response.status_code == 400
    assert response.json()["detail"] == "multipart 'request' part is not valid JSON"
    assert route.await_count == 0


def test_multipart_non_object_request_json_is_a_400():
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": "[]"},
            files={"unused": ("unused.bin", b"x", "application/octet-stream")},
        )
    assert response.status_code == 400
    assert response.json()["detail"] == "multipart 'request' part must be a JSON object"
    assert route.await_count == 0


def test_multipart_empty_asset_part_name_is_a_400():
    payload = _payload(assets={"img-1": {"type": "image", "part": ""}})
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": json.dumps(payload)},
            files={"unused": ("unused.bin", b"x", "application/octet-stream")},
        )
    assert response.status_code == 400
    assert response.json()["detail"] == "asset 'part' must be a non-empty string"
    assert route.await_count == 0


def test_multipart_inline_asset_without_part_passes_through():
    inline = base64.b64encode(PNG).decode()
    payload = _payload(
        assets={"img-1": {"type": "image", "format": "png", "data_base64": inline}}
    )
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            data={"request": json.dumps(payload)},
            files={"unused": ("unused.bin", b"x", "application/octet-stream")},
        )
    assert response.status_code == 200
    assert route.await_args is not None
    assert route.await_args.args[2] == payload


def test_a_systemone_body_over_the_cap_is_a_413(monkeypatch):
    monkeypatch.setattr(openai_routes, "_SYSTEMONE_MAX_BODY_BYTES", 100)
    route = AsyncMock(return_value=SUCCESS)
    with (
        patch.object(openai_routes.gateway, "route_request", route),
        TestClient(_app()) as client,
    ):
        response = client.post(
            "/v1/systemone",
            json=_payload(state="x" * 200),
        )
    assert response.status_code == 413
    assert response.json()["detail"] == "request body too large"
    assert route.await_count == 0


@pytest.mark.anyio
async def test_a_streamed_systemone_body_over_the_cap_is_a_413(monkeypatch):
    monkeypatch.setattr(openai_routes, "_SYSTEMONE_MAX_BODY_BYTES", 20)
    body = json.dumps(_payload()).encode()
    chunks = [body[:10], body[10:], b""]

    async def receive():
        chunk = chunks.pop(0)
        return {
            "type": "http.request",
            "body": chunk,
            "more_body": bool(chunks),
        }

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/systemone",
            "headers": [(b"content-type", b"application/json")],
            "client": ("10.42.1.2", 1234),
            "query_string": b"",
        },
        receive,
    )

    with pytest.raises(HTTPException) as excinfo:
        await openai_routes.systemone(request)

    assert excinfo.value.status_code == 413
    assert excinfo.value.detail == "request body too large"


@pytest.mark.anyio
async def test_the_root_endpoint_lists_systemone():
    from app.main import root

    body = await root()
    assert "/v1/systemone" in body["endpoints"]["openai"]
