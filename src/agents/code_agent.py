from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from src.config.config import OPENAI_API_KEY, OPENAI_MODEL_NAME
from src.tools.execution_tools import extract_python_code
from src.tools.rag_tools import contexts_to_text, infer_library_name_from_query, search_local_rag_with_scores
from src.tools.code_validation_tools import validate_generated_code


def _get_llm() -> ChatOpenAI:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not configured. Add it to .env before using the Code Agent.")
    return ChatOpenAI(model=OPENAI_MODEL_NAME, api_key=OPENAI_API_KEY, temperature=0)


def _looks_like_thin_context(text: str) -> bool:
    text = (text or "").strip()
    if not text:
        return True
    # A title or one-line summary is not enough for API-accurate code generation.
    return len(text) < 900 or text.count("\n") < 3


def _retrieve_context_if_needed(requirements: str, documentation_context: str, library_name: str) -> tuple[str, str]:
    """
    ReAct sometimes passes only a title into documentation_context. This helper keeps
    the ReAct design but makes code generation safer by pulling the latest indexed
    context again when the provided context is too short.
    """
    effective_library = library_name or infer_library_name_from_query(requirements + "\n" + documentation_context)
    if not _looks_like_thin_context(documentation_context):
        return documentation_context, effective_library

    query = " ".join(part for part in [requirements, documentation_context] if part).strip()
    if not query:
        return documentation_context, effective_library

    try:
        docs = search_local_rag_with_scores(query=query, library_name=effective_library, k=5)
        contexts: list[dict[str, Any]] = []
        for doc, score in docs:
            meta = doc.metadata or {}
            contexts.append(
                {
                    "content": doc.page_content,
                    "score": score,
                    "source": meta.get("source", ""),
                    "library": meta.get("library_name") or meta.get("library", ""),
                }
            )
        expanded = contexts_to_text(contexts, max_chars=7000)
        if expanded.strip():
            return expanded, effective_library
    except Exception:
        pass

    return documentation_context, effective_library


@tool
def run_code_agent(
    requirements: str,
    documentation_context: str = "",
    memory_context: str = "",
    library_name: str = "",
) -> dict[str, Any]:
    """
    Drafts a Python implementation and prioritizes retrieved documentation context.
    """
    llm = _get_llm()
    final_context, effective_library = _retrieve_context_if_needed(
        requirements=requirements,
        documentation_context=documentation_context,
        library_name=library_name,
    )

    system_prompt = (
        "You are a specialized Code Generation Agent. Analyze requirements and contexts carefully.\n"
        "Use the provided documentation context as the highest-priority source of truth. "
        "Prefer import paths and component names that appear in the documentation context. "
        "Do not use deprecated APIs when the context shows a newer API. "
        "For Haystack 2.x contexts, avoid legacy imports such as haystack.nodes, haystack.pipelines, "
        "and haystack.document_stores without a modern submodule path. Use Haystack 2.x component imports "
        "such as haystack.document_stores.in_memory, haystack.components.*, haystack.components.joiners, "
        "or haystack_integrations when the docs show backend-specific integrations. "
        "For LangGraph, use StateGraph from langgraph.graph, not a LangGraph() class or @graph.agent. "
        "For AutoGen, do not mix old and new APIs; choose the version reflected by the context and make the sample actually run. "
        "Output ONLY executable Python code inside one markdown block: ```python ... ```. "
        "Do not add explanations outside the code block."
    )

    base_user_prompt = (
        f"Library focus:\n{effective_library or 'unknown'}\n\n"
        f"Requirements:\n{requirements}\n\n"
        f"Documentation context:\n{final_context or 'No documentation context was provided.'}\n\n"
        f"Relevant memory context:\n{memory_context or 'No memory context was provided.'}"
    )

    raw_text = ""
    code_block = ""
    validation = {"passed": False, "issues": ["generation did not run"], "suggestions": []}
    log_messages = [
        "Drafting initial software variant script. Strict context policy enforced.",
        f"Documentation context size used: {len(final_context or '')} characters.",
    ]

    user_prompt = base_user_prompt
    for attempt in range(1, 4):
        response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        raw_text = response.content if isinstance(response.content, str) else str(response.content)
        code_block = extract_python_code(raw_text)
        validation = validate_generated_code(
            code=code_block,
            library_name=effective_library,
            documentation_context=final_context,
            requirements=requirements,
        )
        if validation.get("passed"):
            log_messages.append(f"Code validation passed on attempt {attempt}.")
            break

        log_messages.append(
            f"Code validation failed on attempt {attempt}: " + "; ".join(validation.get("issues", [])[:3])
        )
        feedback = "\n".join(f"- {issue}" for issue in validation.get("issues", []))
        suggestions = "\n".join(f"- {suggestion}" for suggestion in validation.get("suggestions", []))
        user_prompt = (
            base_user_prompt
            + "\n\nThe previous code was rejected by a deterministic validator. Rewrite it completely.\n"
            + f"Validation issues:\n{feedback or '- none'}\n"
            + f"Required corrections:\n{suggestions or '- follow the documentation context exactly'}\n"
            + "Return only one corrected Python markdown code block."
        )

    return {
        "current_code": code_block,
        "raw_response": raw_text,
        "used_context_chars": len(final_context or ""),
        "effective_library": effective_library,
        "validation": validation,
        "log": log_messages,
    }
