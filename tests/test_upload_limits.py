"""Tests for bounded API upload handling."""
import pytest

from backend.upload_limits import (
    DEFAULT_MAX_UPLOAD_BYTES,
    UploadTooLargeError,
    max_upload_bytes,
    read_limited_upload,
)


class FakeUpload:
    def __init__(self, content):
        self.content = content
        self.requested_size = None

    async def read(self, size=-1):
        self.requested_size = size
        return self.content[:size]


def test_default_upload_limit(monkeypatch):
    monkeypatch.delenv("MAX_UPLOAD_BYTES", raising=False)
    assert max_upload_bytes() == DEFAULT_MAX_UPLOAD_BYTES


def test_upload_limit_must_be_positive_integer(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "0")
    with pytest.raises(ValueError, match="positive integer"):
        max_upload_bytes()
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "not-a-number")
    with pytest.raises(ValueError, match="positive integer"):
        max_upload_bytes()


@pytest.mark.asyncio
async def test_read_limited_upload_accepts_payload_within_limit():
    upload = FakeUpload(b"12345")
    assert await read_limited_upload(upload, limit=5) == b"12345"
    assert upload.requested_size == 6


@pytest.mark.asyncio
async def test_read_limited_upload_rejects_oversized_payload():
    upload = FakeUpload(b"123456")
    with pytest.raises(UploadTooLargeError, match="exceeds"):
        await read_limited_upload(upload, limit=5)
    assert upload.requested_size == 6
