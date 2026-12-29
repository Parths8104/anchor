"""Real HTTP routes, Chroma, tokenizer, BM25 and citation parser. Stub the paid calls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from anchor.api.main import app
from anchor.cache import SemanticCache
from anchor.config import get_settings
from anchor.generation.generator import Generator
from anchor.ingestion.embedder import Embedder
from anchor.retrieval.bm25 import BM25Index


def test_cache_capacity_and_scope():
    cache = SemanticCache(max_entries=1)
    cache.put("a", [1.0], "one", top_k=2)
    cache.put("a", [1.0], "two", top_k=2)
    assert cache.get([1.0], top_k=3) is None
    assert cache.stats()["evictions"] == 0
    cache.put("a", [1.0], "three", top_k=3)
    cache.clear()
    assert cache.stats()["evictions"] == 1


def test_http_round_trip(tmp_vector_db, tmp_bm25, monkeypatch):
    monkeypatch.setenv("ANCHOR_CHUNK_TOKENS", "16")
    monkeypatch.setenv("ANCHOR_CHUNK_OVERLAP_TOKENS", "2")
    monkeypatch.setenv("ANCHOR_CACHE_ENABLED", "true")
    get_settings.cache_clear()
    embed = Mock(side_effect=lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(Embedder, "embed", embed)
    with TestClient(app) as client:
        state = app.state.singletons
        completion = Mock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="The site uses FastAPI [1]."),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )
        )
        state.generator.client.chat.completions.create = completion
        doc = {"doc_id": "api", "text": "FastAPI " * 30 + "obsolete", "source_path": "api.md"}
        assert client.post("/ingest/text", json=doc).json()["chunks_written"] > 1
        q = {"question": "Which API framework?"}
        embed.reset_mock()
        a = client.post("/query", json=q).json()
        assert embed.call_count == 1
        b = client.post("/query", json=q).json()
        assert a["citations"] == b["citations"]
        assert b["citations"][0]["source_path"] == "api.md"
        assert b["diagnostics"]["cache_hit"] == "true"
        assert "cached_query" not in b["diagnostics"]
        assert completion.call_count == 1
        assert (
            client.post("/query", json={**q, "top_k": 1}).json()["diagnostics"]["cache_hit"]
            == "false"
        )
        before = client.get("/health").json()
        embed.side_effect = RuntimeError("provider unavailable")
        assert client.post("/ingest/text", json=doc).status_code == 500
        assert client.get("/health").json() == before
        embed.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
        assert client.post("/query", json=q).status_code == 200
        assert (
            client.post("/ingest/text", json={**doc, "text": "FastAPI"}).json()["chunks_written"]
            == 1
        )
        assert client.get("/diagnostics/cache").json()["entries"] == 0
        assert client.get("/health").json()["indexed_chunks"] == 1
        assert BM25Index(tmp_bm25).query("obsolete") == []
        assert client.post("/query", json={"question": " "}).status_code == 422
        print("Cache after replacement", client.get("/diagnostics/cache").json())


def test_bad_citation_is_rejected():
    with pytest.raises(ValueError, match="Citation"):
        Generator._parse_citations("A claim [42].", [])
