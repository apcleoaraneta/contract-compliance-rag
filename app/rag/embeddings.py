import re
import threading
import time
from typing import List

from google import genai
from google.genai import types

from app import config

_client = None
_client_lock = threading.Lock()
DEFAULT_BATCH_SIZE = 50


def _get_client() -> genai.Client:
    global _client
    with _client_lock:
        if _client is None:
            if not config.GEMINI_API_KEY:
                raise ValueError("GEMINI_API_KEY environment variable is not set")
            _client = genai.Client(api_key=config.GEMINI_API_KEY)
        return _client


def _parse_retry_delay(err_str: str, default_sec: float) -> float:
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 1.0, 65.0)
    return default_sec


def embed_texts(
    texts: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_retries: int = 3,
) -> List[List[float]]:
    if not texts:
        return []

    client = _get_client()
    embed_config = types.EmbedContentConfig(
        output_dimensionality=config.EMBEDDING_DIMENSION,
        task_type=task_type,
    )

    all_vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(max_retries):
            try:
                response = client.models.embed_content(
                    model=config.GEMINI_EMBEDDING_MODEL,
                    contents=batch,
                    config=embed_config,
                )
                all_vectors.extend(list(emb.values) for emb in response.embeddings)
                break
            except Exception as exc:
                err_str = str(exc)
                is_transient = "429" in err_str or "503" in err_str or "RESOURCE_EXHAUSTED" in err_str
                if is_transient and attempt < max_retries - 1:
                    time.sleep(_parse_retry_delay(err_str, float(2 ** (attempt + 1))))
                    continue
                raise

    return all_vectors


def embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
    return embed_texts([text], task_type=task_type, batch_size=1)[0]
