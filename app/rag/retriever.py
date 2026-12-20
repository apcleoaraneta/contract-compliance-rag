import re

from qdrant_client.models import FieldCondition, Filter, MatchValue
from rank_bm25 import BM25Okapi

from app.rag.embeddings import embed_text
from app.storage.vector_store import get_qdrant_client, qdrant_lock

COLLECTION_NAME = "contract_chunks"
MAX_BM25_POINTS = 1000
_SCROLL_BATCH_SIZE = 250


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _bm25_search(client, query: str, query_filter, limit: int) -> list[dict]:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    points = []
    next_offset = None
    while len(points) < MAX_BM25_POINTS:
        batch_limit = min(_SCROLL_BATCH_SIZE, MAX_BM25_POINTS - len(points))
        with qdrant_lock:
            batch, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=query_filter,
                limit=batch_limit,
                offset=next_offset,
                with_payload=True,
                with_vectors=False,
            )
        if not batch:
            break
        points.extend(batch)
        if next_offset is None:
            break

    if not points:
        return []

    tokenized_corpus = [_tokenize(p.payload.get("text", "")) for p in points]

    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(query_tokens)

    scored = [(point, float(score)) for point, score in zip(points, bm25_scores) if score > 0]
    scored.sort(key=lambda item: item[1], reverse=True)

    results = []
    for point, score in scored[:limit]:
        results.append({
            "score": score,
            "text": point.payload.get("text", ""),
            "page": point.payload.get("page_number", "Unknown"),
            "document_id": point.payload.get("document_id", ""),
            "filename": point.payload.get("filename", "Unknown"),
            "chunk_id": point.id,
        })
    return results


def _reciprocal_rank_fusion(
    dense_results: list[dict],
    bm25_results: list[dict],
    top_k: int,
    k: int = 60,
) -> list[dict]:
    fused_scores = {}
    items = {}

    for result_list in (dense_results, bm25_results):
        for rank, item in enumerate(result_list, start=1):
            cid = item["chunk_id"]
            if cid not in fused_scores:
                fused_scores[cid] = 0.0
                items[cid] = item

            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rank + k)

    sorted_chunks = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [{**items[cid], "score": round(score, 6)} for cid, score in sorted_chunks[:top_k]]


def retrieve_context(query: str, source_type: str = None, document_id: str = None, top_k: int = 3):
    query_vector = embed_text(query, task_type="RETRIEVAL_QUERY")

    must_conditions = []
    if source_type:
        must_conditions.append(FieldCondition(key="source_type", match=MatchValue(value=source_type)))
    if document_id:
        must_conditions.append(FieldCondition(key="document_id", match=MatchValue(value=document_id)))

    query_filter = Filter(must=must_conditions) if must_conditions else None

    candidate_k = max(top_k * 3, 10)
    client = get_qdrant_client()
    with qdrant_lock:
        search_result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=candidate_k,
        )

    dense_results = []
    for hit in search_result.points:
        dense_results.append({
            "score": hit.score,
            "text": hit.payload.get("text", ""),
            "page": hit.payload.get("page_number", "Unknown"),
            "document_id": hit.payload.get("document_id", ""),
            "filename": hit.payload.get("filename", "Unknown"),
            "chunk_id": hit.id,
        })

    bm25_results = _bm25_search(client, query, query_filter, limit=candidate_k)
    return _reciprocal_rank_fusion(dense_results, bm25_results, top_k=top_k)
