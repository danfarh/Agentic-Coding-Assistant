import re
from typing import Any

from langchain_core.tools import tool

from src.config.config import RAG_RELEVANCE_THRESHOLD
from src.tools.rag_tools import infer_library_name_from_query, normalize_library_name, search_local_rag_with_scores


def _query_terms(text: str) -> set[str]:
    terms = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", (text or "").lower())
    ignored = {
        "the", "and", "for", "with", "using", "implement", "build", "create", "please",
        "give", "sample", "code", "about", "into", "from", "this", "that",
    }
    return {term for term in terms if term not in ignored}


def _lexically_relevant(query: str, content: str, library_name: str) -> bool:
    query_terms = _query_terms(query)
    content_lower = (content or "").lower()
    overlap = sum(1 for term in query_terms if term in content_lower)
    library_ok = not library_name or normalize_library_name(library_name).replace("-", "") in re.sub(r"[^a-z0-9]", "", content_lower)
    return overlap >= 2 and library_ok


@tool
def run_rag_agent(query: str, library_name: str = "") -> dict[str, Any]:
    """
    Queries ChromaDB using a strict score threshold plus a small lexical guard.
    library_name is used as metadata filter. If it is omitted, the tool infers it from the query.
    """
    effective_library = library_name or infer_library_name_from_query(query)
    docs_with_scores = search_local_rag_with_scores(query=query, library_name=effective_library, k=4)
    log_messages = ["Evaluating localized ChromaDB documentation space with strict scoring thresholds."]
    if effective_library:
        log_messages.append(f"Library filter active: {effective_library}")

    strong_docs = []
    for doc, score in docs_with_scores:
        if score <= RAG_RELEVANCE_THRESHOLD or _lexically_relevant(query, doc.page_content, effective_library):
            strong_docs.append((doc, score))

    if strong_docs:
        contexts = []
        for doc, score in strong_docs:
            meta = doc.metadata or {}
            contexts.append(
                {
                    "content": doc.page_content,
                    "score": score,
                    "source": meta.get("source", ""),
                    "library": meta.get("library_name") or meta.get("library", ""),
                    "library_name_normalized": meta.get("library_name_normalized") or meta.get("library_normalized", ""),
                }
            )
        context_text = "\n---\n".join(item[0].page_content for item in strong_docs)
        return {
            "messages": [f"ChromaDB Documentation Context Reference:\n{context_text}"],
            "context": context_text,
            "contexts": contexts,
            "rag_found": True,
            "effective_library": effective_library,
            "log": log_messages + [f"ChromaDB evaluation returned {len(strong_docs)} high-match document(s)."],
            "rag_strong": True,
        }

    return {
        "messages": ["No matching local documentation met the strict relevance score requirements."],
        "context": "",
        "contexts": [],
        "rag_found": False,
        "effective_library": effective_library,
        "log": log_messages + ["ChromaDB index returned zero matching vectors. Routing to external research."],
        "rag_strong": False,
    }
