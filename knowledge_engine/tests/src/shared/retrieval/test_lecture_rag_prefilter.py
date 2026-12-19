"""Lecture RAG source scope and LanceDB prefilter helpers."""

from __future__ import annotations

import asyncio

from knowledge_engine.src.domains.grounding.lecture_rag_source_scope import (
    build_lecture_rag_source_scope,
)
from knowledge_engine.src.domains.grounding.schemas import NodeDataInput
from knowledge_engine.src.shared.vector_store import VectorStore


def test_scope_primary_doc_ids_from_urls():
    node = NodeDataInput(
        node_id="n1",
        title="Test node",
        layer="foundation",
        category="c",
        brief_summary="b",
        core_concepts=["c1"],
    )
    scope = build_lecture_rag_source_scope(
        "cur-1",
        node,
        ["https://example.com/a", "https://example.com/b"],
    )
    assert len(scope.primary_doc_ids) == 2
    assert VectorStore.doc_id_for_url("https://example.com/a") in scope.primary_doc_ids


def test_search_with_empty_allowlist_returns_nothing():
    store = VectorStore()
    out = asyncio.run(
        store.search_rag_chunk_rows(
            "test query",
            limit=5,
            allowed_doc_ids=[],
            prefilter=True,
        )
    )
    assert out == []


def test_append_fine_chunks_uses_primary_doc_ids_only(monkeypatch):
    from knowledge_engine.src.domains.grounding.lecture_rag_source_scope import (
        LectureRagSourceScope,
    )
    from knowledge_engine.src.shared.retrieval import lecture_rag_context as lrc

    calls: list[list[str] | None] = []

    class FakeStore:
        async def search_rag_chunk_rows(self, *args, **kwargs):
            calls.append(kwargs.get("allowed_doc_ids"))
            return []

        async def count_rag_chunks_in_scope(self, allowed):
            return 0

    monkeypatch.setattr(lrc, "VectorStore", lambda: FakeStore())
    scope = LectureRagSourceScope(
        node_id="n1",
        curriculum_id="c1",
        primary_urls=("https://a.com/x", "https://b.com/y"),
        library_urls=(),
        primary_doc_ids=(
            VectorStore.doc_id_for_url("https://a.com/x"),
            VectorStore.doc_id_for_url("https://b.com/y"),
        ),
        library_doc_ids=(),
    )
    lrc._append_fine_rag_chunk_candidates(
        "q",
        [],
        set(),
        scope=scope,
        node_id="n1",
    )
    assert len(calls) >= 1
    assert calls[0] == list(scope.primary_doc_ids)


def test_search_rag_chunk_rows_returns_chunk_vector(monkeypatch):
    """Регрессия: без вектора чанка основной путь лекции заново эмбеддит пул."""
    from knowledge_engine.src.adapters.db.embed_model_guard import expected_embed_model
    from knowledge_engine.src.adapters.db.rag_chunks_schema import (
        COL_CHUNK_VECTOR,
        COL_EMBED_MODEL,
    )
    from knowledge_engine.src.shared import vector_store as vs_mod

    seen: dict[str, object] = {}

    class _FakeStore:
        async def search_similar(self, *_args, include_vector=False, **_kwargs):
            seen["include_vector"] = include_vector
            row = {"doc_id": "d1", "_score": 0.9, COL_EMBED_MODEL: expected_embed_model()}
            if include_vector:
                row["_vector"] = [0.1, 0.2]
            return [row]

    class _FakeEmb:
        def embed_query(self, _text):
            return [1.0, 0.0]

    async def _active():
        return _FakeStore()

    monkeypatch.setattr(vs_mod, "_get_active_vector_store", _active)
    store = VectorStore.__new__(VectorStore)
    store._embeddings = _FakeEmb()
    out = asyncio.run(store.search_rag_chunk_rows("q", limit=5))
    assert seen["include_vector"] is True
    assert out and out[0][COL_CHUNK_VECTOR] == [0.1, 0.2]
