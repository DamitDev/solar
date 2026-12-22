"""Parity between the control System One image validator and the host copy.

Control validates every asset before it forwards the request and the host
validates it again before the pipeline sees it.  The control venv cannot
import ``solar_host``, so the host module is loaded from its source path and
both copies are driven through the same inputs: a limit, a bound or an error
message changed on one side only fails here instead of drifting silently.
Host-only sanitization helpers are deliberately out of the comparison.
"""

import base64
import importlib.util
from pathlib import Path

import pytest

from app.models import systemone_assets

HOST_DECISION_ASSETS = (
    Path(__file__).resolve().parents[2]
    / "solar-host"
    / "solar_host"
    / "servers"
    / "decision_assets.py"
)

SHARED_CONSTANTS = (
    "MAX_IMAGE_BYTES",
    "MIN_IMAGE_DIMENSION",
    "MAX_IMAGE_DIMENSION",
    "PNG_SIGNATURE",
    "JPEG_PREFIX",
)


def _load_host_decision_assets():
    spec = importlib.util.spec_from_file_location(
        "solar_host_decision_assets_parity", HOST_DECISION_ASSETS
    )
    assert spec is not None and spec.loader is not None, HOST_DECISION_ASSETS
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


host_assets = _load_host_decision_assets()


def _outcome(function, *args):
    """Return ``(returned, value)`` or ``(ValueError, message)`` for one call."""
    try:
        return ("returned", function(*args))
    except ValueError as error:
        return ("ValueError", str(error))


def _png_bytes(width=512, height=512):
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + width.to_bytes(4, "big")
        + height.to_bytes(4, "big")
        + b"\x08\x06\x00\x00\x00"
        + b"\x00\x00\x00\x00"
    )


def _jpeg_bytes(width=512, height=512, sof_marker=0xC0):
    app0 = b"\xff\xe0" + (16).to_bytes(2, "big") + b"JFIF\x00" + b"\x00" * 9
    sof = (
        bytes([0xFF, sof_marker])
        + (17).to_bytes(2, "big")
        + b"\x08"
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + b"\x03"
        + b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    )
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _wrapped_b64(data: bytes) -> str:
    encoded = _b64(data)
    lines = [encoded[index : index + 20] for index in range(0, len(encoded), 20)]
    return "\r\n".join(lines)


PNG = _png_bytes()
JPEG = _jpeg_bytes()


def test_the_image_limits_match_the_host():
    for name in SHARED_CONSTANTS:
        assert getattr(systemone_assets, name) == getattr(host_assets, name), name


def test_the_limit_values_are_the_contract():
    assert systemone_assets.MAX_IMAGE_BYTES == 16 * 1024 * 1024
    assert host_assets.MAX_IMAGE_BYTES == 16 * 1024 * 1024
    assert systemone_assets.MIN_IMAGE_DIMENSION == 280
    assert host_assets.MIN_IMAGE_DIMENSION == 280
    assert systemone_assets.MAX_IMAGE_DIMENSION == 1568
    assert host_assets.MAX_IMAGE_DIMENSION == 1568


OVERSIZED_PNG = PNG + b"\x00" * (systemone_assets.MAX_IMAGE_BYTES + 1 - len(PNG))

VALIDATE_CASES = [
    pytest.param("png", _b64(PNG), id="valid-png"),
    pytest.param("png", _b64(_png_bytes(280, 1568)), id="png-min-by-max-side"),
    pytest.param("jpeg", _b64(JPEG), id="valid-jpeg"),
    pytest.param("jpeg", _b64(_jpeg_bytes(1568, 280)), id="jpeg-max-by-min-side"),
    pytest.param(
        "jpeg", _b64(_jpeg_bytes(512, 512, sof_marker=0xC2)), id="progressive-jpeg"
    ),
    pytest.param("jpg", _b64(JPEG), id="jpg-alias"),
    pytest.param(" PNG ", _b64(PNG), id="format-is-stripped-and-lowercased"),
    pytest.param("png", f"  {_b64(PNG)}\n", id="payload-is-stripped"),
    pytest.param("png", _wrapped_b64(PNG), id="wrapped-base64-payload"),
    pytest.param(None, _b64(PNG), id="missing-format"),
    pytest.param(b"png", _b64(PNG), id="non-string-format"),
    pytest.param("gif", _b64(PNG), id="unsupported-format"),
    pytest.param("png", None, id="missing-payload"),
    pytest.param("png", "", id="empty-payload"),
    pytest.param("png", "   ", id="blank-payload"),
    pytest.param("png", "not base64!", id="not-base64"),
    pytest.param("png", "http://169.254.169.254/latest/meta-data", id="url-payload"),
    pytest.param("png", "/etc/passwd", id="path-payload"),
    pytest.param("png", _b64(JPEG), id="jpeg-bytes-claimed-as-png"),
    pytest.param("jpeg", _b64(PNG), id="png-bytes-claimed-as-jpeg"),
    pytest.param("png", _b64(b"\x89PNG\r\n\x1a\n"), id="png-without-ihdr"),
    pytest.param("png", _b64(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20), id="png-wrong-ihdr"),
    pytest.param("png", _b64(_png_bytes(279, 512)), id="png-too-narrow"),
    pytest.param("png", _b64(_png_bytes(512, 1569)), id="png-too-tall"),
    pytest.param(
        "jpeg", _b64(b"\xff\xd8\xff\xe0\x00\x01"), id="jpeg-invalid-segment-length"
    ),
    pytest.param(
        "jpeg", _b64(b"\xff\xd8\xff\xe0\x00\x10"), id="jpeg-segment-past-the-end"
    ),
    pytest.param(
        "jpeg", _b64(b"\xff\xd8\xff\xda" + b"\x00" * 16), id="jpeg-without-frame"
    ),
    pytest.param("png", _b64(OVERSIZED_PNG), id="png-over-16-mib"),
]


@pytest.mark.parametrize(("format_value", "data_base64"), VALIDATE_CASES)
def test_validate_systemone_image_matches_the_host(format_value, data_base64):
    assert _outcome(
        systemone_assets.validate_systemone_image, format_value, data_base64
    ) == _outcome(host_assets.validate_systemone_image, format_value, data_base64)


def test_wrapped_base64_payload_is_accepted_and_canonicalized():
    wrapped = _wrapped_b64(PNG)
    assert "\r\n" in wrapped

    expected = ("png", _b64(PNG))
    assert systemone_assets.validate_systemone_image("png", wrapped) == expected
    assert host_assets.validate_systemone_image("png", wrapped) == expected


DIMENSION_CASES = [
    pytest.param("png", PNG, id="png"),
    pytest.param("png", _png_bytes(280, 1568), id="png-bounds"),
    pytest.param("png", b"not a png", id="png-garbage"),
    pytest.param("png", b"", id="png-empty"),
    pytest.param("jpeg", JPEG, id="jpeg"),
    pytest.param("jpeg", _jpeg_bytes(512, 512, sof_marker=0xC2), id="jpeg-sof2"),
    pytest.param("jpeg", b"\xff\xd8", id="jpeg-truncated"),
    pytest.param("jpeg", b"\xff\xd8\xff\xe0\x00\x02", id="jpeg-empty-segment"),
    pytest.param("png", JPEG, id="jpeg-bytes-as-png"),
    pytest.param("jpeg", PNG, id="png-bytes-as-jpeg"),
]


@pytest.mark.parametrize(("image_format", "data"), DIMENSION_CASES)
def test_image_dimensions_match_the_host(image_format, data):
    assert _outcome(systemone_assets.image_dimensions, data, image_format) == _outcome(
        host_assets.image_dimensions, data, image_format
    )


@pytest.mark.parametrize(
    "value",
    ["png", "PNG", "png ", "jpeg", " JPEG ", "jpg", "JPG", "gif", "wav", "", None, 7],
)
def test_normalize_image_format_matches_the_host(value):
    assert _outcome(systemone_assets.normalize_image_format, value) == _outcome(
        host_assets.normalize_image_format, value
    )
