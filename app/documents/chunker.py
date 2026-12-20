import re
from typing import List
from app.documents.schemas import Document, Chunk


def _normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _find_split_point(text: str, start: int, max_end: int) -> int:
    if max_end >= len(text):
        return len(text)

    min_pos = start + (max_end - start) // 2

    for sep in ("\n\n", "\n"):
        idx = text.rfind(sep, min_pos, max_end)
        if idx != -1:
            return idx

    best_sentence = max(
        text.rfind(". ", min_pos, max_end),
        text.rfind("? ", min_pos, max_end),
        text.rfind("! ", min_pos, max_end),
    )
    if best_sentence != -1:
        return best_sentence + 1

    space_idx = text.rfind(" ", min_pos, max_end)
    if space_idx != -1:
        return space_idx

    return max_end


def chunk_document(document: Document, chunk_size: int = 1000, overlap: int = 150) -> List[Chunk]:
    chunks = []
    chunk_global_index = 0

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size and overlap must be positive")

    for page_num, page_text in document.pages.items():

        clean_text = _normalize_text(page_text or "")
        if not clean_text:
            continue

        start = 0
        text_length = len(clean_text)

        while start < text_length:
            max_end = min(start + chunk_size, text_length)
            end = _find_split_point(clean_text,start,max_end)

            chunk_text = clean_text[start:end].strip()

            if chunk_text:
                chunk = Chunk(
                    document_id=document.document_id,
                    page_number=page_num,
                    chunk_index=chunk_global_index,
                    text=chunk_text,
                    metadata={"filename": document.filename},
                )
                chunks.append(chunk)
                chunk_global_index += 1
            

            
            if end >= text_length:
                break
            start = max(end - overlap, start + 1)

            if overlap == 0:
                while start < text_length and clean_text[start].isspace():
                    start += 1
            
            else:
                if start > 0 and not clean_text[start-1].isspace():
                    next_space = clean_text.find(" ",start,end)

                    if next_space != -1:
                        start = next_space + 1
                        

    return chunks
