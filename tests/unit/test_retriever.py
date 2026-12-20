from types import SimpleNamespace

from app.rag import retriever
from app.rag.retriever import _bm25_search, _reciprocal_rank_fusion, _tokenize
from app.review.pipeline import build_search_query


def test_tokenize_strips_punctuation_and_lowercases():
    assert _tokenize("GDPR, CCPA & 30-day DPA!") == ["gdpr", "ccpa", "30", "day", "dpa"]
    assert _tokenize("   ") == []


def test_reciprocal_rank_fusion_boosts_consensus_hits():
    dense = [
        {"chunk_id": "A", "score": 0.92, "text": "only dense"},
        {"chunk_id": "B", "score": 0.85, "text": "both dense and bm25"},
    ]
    bm25 = [
        {"chunk_id": "B", "score": 6.4, "text": "both dense and bm25"},
        {"chunk_id": "C", "score": 5.1, "text": "only bm25"},
    ]

    fused = _reciprocal_rank_fusion(dense, bm25, top_k=2, k=60)
    assert len(fused) == 2
    assert fused[0]["chunk_id"] == "B"
    assert fused[0]["score"] > fused[1]["score"]
    assert dense[1]["score"] == 0.85


def test_build_search_query_resolves_aliases():
    assert "preexisting IP" in build_search_query("ip")
    assert "GDPR" in build_search_query("dpa")
    assert "automatic renewal" in build_search_query("auto-renewal")
    assert build_search_query("custom_topic") == "custom_topic"


def test_bm25_search_paginates_scroll_results(monkeypatch):
    pages = {
        None: (
            [
                SimpleNamespace(id="p1", payload={"text": "standard payment clause", "page_number": 1}),
                SimpleNamespace(id="p2", payload={"text": "governing law delaware", "page_number": 1}),
            ],
            "offset-2",
        ),
        "offset-2": (
            [
                SimpleNamespace(id="p3", payload={"text": "unlimited liability cap", "page_number": 2}),
                SimpleNamespace(id="p4", payload={"text": "notice address section", "page_number": 2}),
            ],
            "offset-3",
        ),
        "offset-3": (
            [SimpleNamespace(id="p5", payload={"text": "unlimited liability beyond cap", "page_number": 3})],
            None,
        ),
    }
    seen_offsets = []

    class FakeClient:
        def scroll(self, collection_name, scroll_filter, limit, offset, with_payload, with_vectors):
            seen_offsets.append(offset)
            return pages[offset]

    monkeypatch.setattr(retriever, "MAX_BM25_POINTS", 4)
    results = _bm25_search(FakeClient(), "unlimited liability", None, limit=5)

    assert seen_offsets == [None, "offset-2"]
    assert len(results) == 1
    assert results[0]["chunk_id"] == "p3"
