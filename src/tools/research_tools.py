from typing import Any


def execute_external_web_search(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """
    Performs real-time web exploration to find updated library specifications.
    Returns a simple normalized payload used by the Research Agent.
    """
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        results: list[dict[str, Any]] = []
        with DDGS(timeout=20) as ddgs:
            for item in ddgs.text(query, max_results=max_results, safesearch="moderate"):
                results.append(
                    {
                        "title": item.get("title", ""),
                        "body": item.get("body", item.get("snippet", "")),
                        "url": item.get("href", item.get("url", "")),
                    }
                )
        return results
    except Exception:
        return []
