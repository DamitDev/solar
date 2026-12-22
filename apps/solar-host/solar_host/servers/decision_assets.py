"""Validation and sanitization for System One image assets on the host.

The HuggingFace decision pipeline passes each asset's ``data_base64`` value to
``transformers.image_utils.load_image``, which also accepts http(s) URLs and
local filesystem paths.  Host requests must therefore only ever hand it a
validated data URL: validate the base64 payload, format, byte size and pixel
dimensions here, then canonicalize it before the pipeline sees it.
"""

import base64
import binascii
import re
import struct
from typing import Any

MAX_IMAGE_BYTES = 16 * 1024 * 1024
MIN_IMAGE_DIMENSION = 280
MAX_IMAGE_DIMENSION = 1568

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_PREFIX = b"\xff\xd8\xff"

_ALLOWED_FORMATS = {
    "png": "png",
    "jpeg": "jpeg",
    "jpg": "jpeg",
}

_JPEG_SOF_MARKERS = frozenset(
    marker for marker in range(0xC0, 0xD0) if marker not in (0xC4, 0xC8, 0xCC)
)

_ASCII_WHITESPACE = str.maketrans("", "", " \t\r\n\v\f")


def normalize_image_format(value: object) -> str:
    """Normalize an asset format to the canonical ``png``/``jpeg`` value."""
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 — request validation needs ValueError
            "asset 'format' must be 'png' or 'jpeg'"
        )
    normalized = value.strip().lower()
    if normalized not in _ALLOWED_FORMATS:
        raise ValueError("asset 'format' must be 'png' or 'jpeg'")
    return _ALLOWED_FORMATS[normalized]


def _png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or not data.startswith(PNG_SIGNATURE):
        raise ValueError("asset image is not a valid PNG")
    if data[12:16] != b"IHDR":
        raise ValueError("asset PNG is missing its IHDR header")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        raise ValueError("asset image is not a valid JPEG")
    index = 2
    while index < len(data):
        if data[index] != 0xFF:
            index += 1
            continue
        while index < len(data) and data[index] == 0xFF:
            index += 1
        if index >= len(data):
            break
        marker = data[index]
        index += 1
        if marker in (0xD8, 0xD9):
            continue
        if marker == 0xDA:
            break
        if index + 2 > len(data):
            break
        length = int.from_bytes(data[index : index + 2], "big")
        if length < 2 or index + length > len(data):
            raise ValueError("asset JPEG has an invalid segment length")
        if marker in _JPEG_SOF_MARKERS:
            if length < 7:
                raise ValueError("asset JPEG has an invalid frame header")
            height = int.from_bytes(data[index + 3 : index + 5], "big")
            width = int.from_bytes(data[index + 5 : index + 7], "big")
            return width, height
        index += length
    raise ValueError("asset JPEG is missing its frame dimensions")


def image_dimensions(data: bytes, image_format: str) -> tuple[int, int]:
    """Return ``(width, height)`` parsed from the image header."""
    if image_format == "png":
        return _png_dimensions(data)
    return _jpeg_dimensions(data)


def validate_systemone_image(
    format_value: object, data_base64: object
) -> tuple[str, str]:
    """Validate one asset image and return canonical ``(format, base64)``."""
    image_format = normalize_image_format(format_value)
    if not isinstance(data_base64, str) or not data_base64.strip():
        raise ValueError("asset 'data_base64' must be a non-empty base64 string")
    # transformers' ``load_image`` decodes the payload with
    # ``base64.decodebytes``, which ignores whitespace, so a wrapped payload
    # is valid there. Strip ASCII whitespace before the strict decode; the
    # magic-byte and dimension checks below still guarantee a valid image.
    encoded = data_base64.translate(_ASCII_WHITESPACE)
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(
            "asset 'data_base64' must be valid base64-encoded image data"
        ) from error
    if not decoded:
        raise ValueError("asset 'data_base64' must contain image bytes")
    if len(decoded) > MAX_IMAGE_BYTES:
        raise ValueError("asset image exceeds the 16 MiB limit")
    if image_format == "png" and not decoded.startswith(PNG_SIGNATURE):
        raise ValueError("asset image bytes do not match format 'png'")
    if image_format == "jpeg" and not decoded.startswith(JPEG_PREFIX):
        raise ValueError("asset image bytes do not match format 'jpeg'")
    width, height = image_dimensions(decoded, image_format)
    if not (
        MIN_IMAGE_DIMENSION <= width <= MAX_IMAGE_DIMENSION
        and MIN_IMAGE_DIMENSION <= height <= MAX_IMAGE_DIMENSION
    ):
        raise ValueError(
            "asset image dimensions must be 280-1568 px per side, "
            f"got {width}x{height}"
        )
    return image_format, base64.b64encode(decoded).decode("ascii")


def sanitize_systemone_assets(
    assets: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Validate every asset and rewrite ``data_base64`` to a safe data URL.

    ``load_image`` special-cases strings starting with ``data:image/`` and
    decodes the payload directly, so the canonical value can never take its
    http(s)-URL or filesystem-path branches.
    """
    sanitized: dict[str, dict[str, Any]] = {}
    for ref, asset in assets.items():
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("asset reference keys must be non-empty strings")
        if not isinstance(asset, dict):
            raise ValueError(  # noqa: TRY004 — request validation needs ValueError
                f"asset '{ref}' must be an object"
            )
        asset_type = asset.get("type")
        if asset_type not in (None, "", "image"):
            raise ValueError(f"asset '{ref}' must have type 'image'")
        image_format, encoded = validate_systemone_image(
            asset.get("format"), asset.get("data_base64")
        )
        sanitized[ref] = {
            **asset,
            "format": image_format,
            "data_base64": f"data:image/{image_format};base64,{encoded}",
        }
    return sanitized


_DATA_URL_PAYLOAD = re.compile(r"(data:image/[A-Za-z0-9.+-]+;base64,)[A-Za-z0-9+/=]+")
# Require the data-URI marker: a bare run of letters, digits and slashes is more
# likely a long path or model id than an image payload.
_LONG_BASE64_RUN = re.compile(r"(base64,)[A-Za-z0-9+/]{64,}={0,2}")


def sanitize_decision_error(error: BaseException, limit: int = 500) -> str:
    """Bound an error message and redact image payloads before logging/returning."""
    text = str(error)
    text = _DATA_URL_PAYLOAD.sub(r"\1[redacted]", text)
    text = _LONG_BASE64_RUN.sub(r"\1[redacted]", text)
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text
