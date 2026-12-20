import os
import threading
from qdrant_client import QdrantClient
from app.config import QDRANT_URL, QDRANT_API_KEY

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))
db_path = os.path.join(root_dir, "local_qdrant_db")
qdrant_lock = threading.Lock()

_client = None


def get_qdrant_client():
    global _client

    with qdrant_lock:
        if _client is None:
            if QDRANT_URL:
                _client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)
            else:
                _client = QdrantClient(path=db_path)
        return _client


def close_qdrant_client():
    global _client

    with qdrant_lock:
        if _client is not None:
            try:
                _client.close()
            finally:
                _client = None
