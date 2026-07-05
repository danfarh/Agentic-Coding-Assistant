from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from src.config.config import OPENAI_API_KEY, OPENAI_MODEL_NAME
from src.tools.execution_tools import extract_python_code
from src.tools.code_validation_tools import validate_generated_code


def _get_llm() -> ChatOpenAI:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not configured. Add it to .env before using the Repair Agent.")
    return ChatOpenAI(model=OPENAI_MODEL_NAME, api_key=OPENAI_API_KEY, temperature=0)


@tool
def run_repair_agent(current_code: str, stderr: str, documentation_context: str = "") -> dict[str, Any]:
    """
    Repairs syntax, import-path, or runtime logic errors.
    Dependency errors are returned unchanged because they require installation, not code repair.
    """
    if "DEPENDENCY_ERROR" in (stderr or ""):
        return {
            "current_code": current_code,
            "errors": stderr,
            "repair_skipped": True,
            "log": ["Repair skipped because the failure is a missing dependency, not a code defect."],
        }

    llm = _get_llm()
    system_prompt = (
        "You are an automated Software Engineering Repair Agent. Fix code defects, syntax errors, "
        "wrong import paths, and runtime logic errors. Use documentation context when provided. "
        "Output ONLY the fully corrected Python script inside one markdown block."
    )

    troubleshooting_payload = (
        f"Faulty Code Block:\n```python\n{current_code}\n```\n\n"
        f"Compiling Stderr Trace:\n{stderr}\n\n"
        f"Documentation Context:\n{documentation_context or 'No documentation context was provided.'}\n\n"
        "Return the corrected script."
    )

    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=troubleshooting_payload)])
    raw_content = response.content if isinstance(response.content, str) else str(response.content)
    repaired_code = extract_python_code(raw_content)
    validation = validate_generated_code(
        code=repaired_code,
        library_name="",
        documentation_context=documentation_context,
        requirements=stderr,
    )

    return {
        "current_code": repaired_code,
        "errors": stderr,
        "repair_skipped": False,
        "validation": validation,
        "log": [
            "Repair loop activated. Re-engineering script mutation to resolve tracebacks.",
            "Repair validation passed." if validation.get("passed") else "Repair validation found issues: " + "; ".join(validation.get("issues", [])[:3]),
        ],
    }
