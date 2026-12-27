"""Bounded upload reading helpers shared by API endpoints."""
from __future__ import annotations

import os

DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class UploadTooLargeError(ValueError):
    """Raised when an uploaded payload exceeds the configured byte limit."""


def max_upload_bytes() -> int:
    """Return a validated upload limit; default to 10 MiB."""
    raw = os.getenv("MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES))
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("MAX_UPLOAD_BYTES must be a positive integer.") from exc
    if value <= 0:
        raise ValueError("MAX_UPLOAD_BYTES must be a positive integer.")
    return value


async def read_limited_upload(upload, limit: int | None = None) -> bytes:
    """Read at most limit + 1 bytes so oversized requests are rejected early."""
    byte_limit = max_upload_bytes() if limit is None else limit
    if byte_limit <= 0:
        raise ValueError("Upload limit must be a positive integer.")
    content = await upload.read(byte_limit + 1)
    if len(content) > byte_limit:
        raise UploadTooLargeError(
            f"Uploaded file exceeds the {byte_limit}-byte limit."
        )
    return content
