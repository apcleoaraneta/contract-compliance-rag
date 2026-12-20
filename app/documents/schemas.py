import uuid
from pydantic import BaseModel, Field


class Document(BaseModel):
    document_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    pages: dict[int, str]


class Chunk(BaseModel):
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    metadata: dict = Field(default_factory=dict)
