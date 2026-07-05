import hashlib
import math
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.config import (
    CHROMA_DB_DIR,
    DOCS_COLLECTION,
    MEMORY_COLLECTION,
    OPENAI_API_KEY,
    REQUEST_TIMEOUT,
)

try:
    from langchain_core.embeddings import Embeddings
except Exception:
    class Embeddings:
        pass


class HashingEmbeddings(Embeddings):
    """Small deterministic fallback embeddings so the UI can start without an API key."""

    def __init__(self, dimensions: int = 512) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]+|\d+|[\u0600-\u06FF]+", (text or "").lower())
        counts = Counter(tokens)
        vector = [0.0] * self.dimensions
        for token, count in counts.items():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[idx] += sign * float(count)
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def normalize_library_name(library_name: str = "") -> str:
    """Normalizes library names so Haystack, haystack, and haystack-ai style values match."""
    return re.sub(r"[^a-z0-9]+", "-", (library_name or "").strip().lower()).strip("-")


def infer_library_name_from_query(query: str) -> str:
    """
    Lightweight library-focus extraction used when the coordinator omits library_name.
    It avoids hard-coding a specific library and only reads clear phrases like:
    'in Haystack', 'with langgraph', 'using pydantic-ai', 'for numpy'.
    """
    text = (query or "").strip()
    if not text:
        return ""

    patterns = [
        r"\b(?:in|with|using|for|about)\s+([A-Za-z][A-Za-z0-9_.-]{1,40})\b",
        r"\b([A-Za-z][A-Za-z0-9_.-]{1,40})\s+(?:agent|retriever|pipeline|framework|library|docs|documentation)\b",
    ]
    stop_words = {
        "python", "sample", "code", "multi", "agent", "hybrid", "retriever", "pipeline",
        "framework", "library", "documentation", "docs", "implement", "build", "create",
        "question", "example", "please", "give", "me", "the", "a", "an",
    }
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip(" .,:;()[]{}\n\t")
            normalized = normalize_library_name(candidate)
            if normalized and normalized not in stop_words and not normalized.isdigit():
                return candidate

    return ""


def _get_embeddings():
    if OPENAI_API_KEY:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    return HashingEmbeddings()


def _get_chroma(collection_name: str):
    try:
        from langchain_chroma import Chroma
    except ImportError:
        from langchain_community.vectorstores import Chroma

    persist_dir = Path(CHROMA_DB_DIR)
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name,
        embedding_function=_get_embeddings(),
        persist_directory=str(persist_dir),
    )


docs_vectorstore = _get_chroma(DOCS_COLLECTION)
memory_vectorstore = _get_chroma(MEMORY_COLLECTION)


def _clean_html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "noscript", "nav", "footer", "header", "svg"]):
        element.extract()
    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _split_text(text: str, chunk_size: int = 1200, chunk_overlap: int = 200) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n```", "\n\n", "\n", ". ", " ", ""],
    )
    return [chunk for chunk in splitter.split_text(text or "") if chunk.strip()]


def _library_filter(library_name: str) -> dict[str, str] | None:
    normalized = normalize_library_name(library_name)
    return {"library_name_normalized": normalized} if normalized else None


def _domain_from_url(url: str) -> str:
    try:
        return urlparse(url or "").netloc.lower()
    except Exception:
        return ""


@tool
def save_solution_to_long_term_chroma(user_question: str, final_code: str, insights: str) -> str:
    """Archives successfully verified code solutions into persistent memory."""
    try:
        structured_content = f"Question Context:\n{user_question}\n\nVerified Implementation Blueprint:\n{insights}\n\nCode:\n{final_code}"
        metadata = {
            "id": int(datetime.timestamp(datetime.now())),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "user_question": user_question,
            "final_code": final_code,
        }
        memory_vectorstore.add_documents([Document(page_content=structured_content, metadata=metadata)])
        try:
            memory_vectorstore.persist()
        except Exception:
            pass
        return "Success: Solution reliably stored within ChromaDB Long-Term Memory collection."
    except Exception as exc:
        return f"Failed to preserve memory record: {exc}"


def search_local_rag(query: str, library_name: str = "", k: int = 3) -> list[Document]:
    """Queries local documentation, using metadata filtering when a library is provided."""
    effective_library = library_name or infer_library_name_from_query(query)
    metadata_filter = _library_filter(effective_library)
    if metadata_filter:
        return docs_vectorstore.similarity_search(query, k=k, filter=metadata_filter)
    return docs_vectorstore.similarity_search(query, k=k)


def search_local_rag_with_scores(query: str, library_name: str = "", k: int = 3) -> list[tuple[Document, float]]:
    """Returns scored docs while preventing cross-library leakage when a library can be inferred."""
    effective_library = library_name or infer_library_name_from_query(query)
    metadata_filter = _library_filter(effective_library)
    if metadata_filter:
        return docs_vectorstore.similarity_search_with_score(query, k=k, filter=metadata_filter)
    return docs_vectorstore.similarity_search_with_score(query, k=k)


def ingest_url(url: str, library_name: str) -> dict[str, Any]:
    """
    Crawls a documentation URL, extracts full HTML text, chunks it, and indexes it into ChromaDB.
    """
    try:
        library_name = library_name or infer_library_name_from_query(url) or "unknown"
        headers = {"User-Agent": "py-agent-project/1.0"}
        response = requests.get(url, timeout=REQUEST_TIMEOUT, headers=headers)
        response.raise_for_status()
        plain_text = _clean_html_to_text(response.text)
        chunks = _split_text(plain_text)
        normalized = normalize_library_name(library_name)
        domain = _domain_from_url(url)

        documents = [
            Document(
                page_content=f"Library Context: {library_name}\nSource: {url}\n\n{text}",
                metadata={
                    "source": url,
                    "source_domain": domain,
                    "library": library_name,
                    "library_name": library_name,
                    "library_name_normalized": normalized,
                    "library_normalized": normalized,
                    "index": i,
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                },
            )
            for i, text in enumerate(chunks)
        ]
        if documents:
            docs_vectorstore.add_documents(documents)
            try:
                docs_vectorstore.persist()
            except Exception:
                pass
        return {
            "chunk_count": len(documents),
            "library_name": library_name,
            "library_name_normalized": normalized,
            "url": url,
        }
    except Exception as exc:
        raise RuntimeError(f"Failed parsing ingestion source: {exc}") from exc


def search_solutions(query: str, k: int = 5) -> list[dict[str, Any]]:
    try:
        docs = memory_vectorstore.similarity_search(query, k=k)
        solution_cards = []
        for i, doc in enumerate(docs):
            meta = doc.metadata or {}
            solution_cards.append(
                {
                    "id": meta.get("id", i + 1),
                    "created_at": meta.get("created_at", datetime.now().strftime("%Y-%m-%d %H:%M")),
                    "question": meta.get("user_question", "Historical Request Query"),
                    "final_answer": doc.page_content[:1000],
                    "final_code": meta.get("final_code", "# No script code segment cached."),
                }
            )
        return solution_cards
    except Exception:
        return []


def store_verified_solution(question: str, final_code: str, answer_text: str) -> None:
    doc_payload = f"Resolution Outline:\n{answer_text}\n\nCode:\n{final_code}"
    metadata = {
        "id": int(datetime.timestamp(datetime.now())),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "user_question": question,
        "final_code": final_code,
    }
    memory_vectorstore.add_documents([Document(page_content=doc_payload, metadata=metadata)])


def index_new_document(content: str, metadata: dict[str, Any]) -> None:
    """Chunks and indexes dynamically discovered fallback snippets directly into ChromaDB."""
    try:
        metadata = dict(metadata or {})
        library_name = metadata.get("library_name") or metadata.get("library") or "unknown"
        normalized = normalize_library_name(library_name)
        metadata["library"] = library_name
        metadata["library_name"] = library_name
        metadata["library_name_normalized"] = normalized
        metadata["library_normalized"] = normalized
        metadata.setdefault("source_domain", _domain_from_url(metadata.get("source", "")))
        doc = Document(page_content=content or "", metadata=metadata)
        split_docs = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents([doc])
        if split_docs:
            docs_vectorstore.add_documents(split_docs)
            try:
                docs_vectorstore.persist()
            except Exception:
                pass
    except Exception as exc:
        print(f"Warning: Dynamic indexing failed: {exc}")


def contexts_to_text(contexts: list[dict[str, Any]] | list[Document], max_chars: int = 5000) -> str:
    blocks: list[str] = []
    for item in contexts:
        if isinstance(item, Document):
            meta = item.metadata or {}
            blocks.append(f"Source: {meta.get('source', '')}\n{item.page_content}")
        elif isinstance(item, dict):
            blocks.append(f"Source: {item.get('source', '')}\n{item.get('content', '')}")
    return "\n\n---\n\n".join(blocks)[:max_chars]
