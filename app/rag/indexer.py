from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import EMBEDDING_DIMENSION
from app.documents.chunker import chunk_document
from app.documents.schemas import Document
from app.rag.embeddings import embed_texts
from app.storage.vector_store import get_qdrant_client, qdrant_lock

COLLECTION_NAME = "contract_chunks"
MAX_CHUNKS = 400


def ensure_collection_exists():
    client = get_qdrant_client()
    with qdrant_lock:
        if not client.collection_exists(COLLECTION_NAME):
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=EMBEDDING_DIMENSION, distance=Distance.COSINE),
            )


def index_document(document: Document, source_type: str = "contract"):
    chunks = chunk_document(document)
    if not chunks:
        raise ValueError("No extractable text found in PDF")
    if len(chunks) > MAX_CHUNKS:
        raise ValueError(f"Document exceeds maximum allowed chunk count of {MAX_CHUNKS}")

    ensure_collection_exists()

    vectors = embed_texts([chunk.text for chunk in chunks], task_type="RETRIEVAL_DOCUMENT")
    points = []
    for chunk, vector in zip(chunks, vectors):
        payload = {
            "document_id": chunk.document_id,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "source_type": source_type,
            "filename": chunk.metadata.get("filename", ""),
        }

        points.append(
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload=payload,
            )
        )

    client = get_qdrant_client()
    with qdrant_lock:
        client.upsert(collection_name=COLLECTION_NAME, points=points)
