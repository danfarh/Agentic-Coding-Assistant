from typing import Any

from langchain_core.tools import tool

from src.tools.research_tools import execute_external_web_search
from src.tools.rag_tools import infer_library_name_from_query, ingest_url, index_new_document, normalize_library_name


@tool
def run_research_agent(query: str, library_name: str = "", max_results: int = 3) -> dict[str, Any]:
    """
    Searches the web and deep-crawls discovered documentation pages.
    Falls back to indexing snippets only when full-page ingestion fails.
    """
    effective_library = library_name or infer_library_name_from_query(query) or "unknown"
    log_entries = ["Fallback policy active: Launching deep-crawl research tool orchestration."]
    log_entries.append(f"Library focus for indexing: {effective_library}")

    search_query = query
    if effective_library and normalize_library_name(effective_library) != "unknown":
        search_query = f"{query} {effective_library} official documentation"

    web_hits = execute_external_web_search(query=search_query, max_results=max_results)

    if not web_hits:
        return {
            "messages": ["Web search failed to discover matching technical documentation."],
            "log": log_entries + ["Web discovery process returned zero matches."],
            "used_web": True,
            "ingested_urls": [],
            "search_results": [],
            "effective_library": effective_library,
        }

    urls_crawled: list[str] = []
    search_results: list[dict[str, Any]] = []

    for hit in web_hits[:max_results]:
        url = hit.get("url") or ""
        title = hit.get("title") or ""
        body = hit.get("body") or ""
        if not url:
            continue

        urls_crawled.append(url)
        search_results.append({"title": title, "url": url, "snippet": body})
        try:
            ingest_url(url, library_name=effective_library)
            log_entries.append(f"Successfully deep-indexed full content from: {url}")
        except Exception:
            index_new_document(
                body,
                {
                    "source": url,
                    "title": title,
                    "library": effective_library,
                    "library_name": effective_library,
                },
            )
            log_entries.append(f"Deep-crawl failed. Indexed fallback snippet for: {url}")

    return {
        "messages": [
            "External Research Successful. Documentation was indexed into local Vector DB. "
            "Run RAG again to retrieve the newly indexed context."
        ],
        "log": log_entries,
        "used_web": True,
        "ingested_urls": urls_crawled,
        "search_results": search_results,
        "effective_library": effective_library,
    }
