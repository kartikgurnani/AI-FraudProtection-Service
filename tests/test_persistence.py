"""Tests for optional fraud assessment persistence configuration."""
import pytest

from backend import persistence


def test_persistence_is_disabled_without_backend(monkeypatch):
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)
    assert persistence.get_storage_backend() is None
    assert persistence.save_assessment({"risk_level": "low"}) is False


@pytest.mark.parametrize("backend", ["postgres", "mongodb", "cloudsql"])
def test_supported_backends(monkeypatch, backend):
    monkeypatch.setenv("STORAGE_BACKEND", backend)
    assert persistence.get_storage_backend() == backend


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "redis")
    with pytest.raises(ValueError, match="Unsupported STORAGE_BACKEND"):
        persistence.get_storage_backend()


def test_assessment_document_excludes_transaction_features():
    document = persistence._assessment_document(
        {"risk_level": "high", "probability": 0.91},
        {"model_used": "lr1"},
    )
    assert document["assessment"]["risk_level"] == "high"
    assert document["metadata"] == {"model_used": "lr1"}
    assert "transaction" not in document
    assert document["created_at"]
