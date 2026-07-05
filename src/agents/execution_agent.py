from typing import Any

from langchain_core.tools import tool

from src.tools.execution_tools import run_isolated_python_script
from src.tools.code_validation_tools import validate_generated_code


@tool
def run_execution_agent(current_code: str, timeout_seconds: int = 10) -> dict[str, Any]:
    """
    Runs Python code in a sandboxed subprocess.
    Missing packages are marked as dependency errors so they are not sent to repair.
    """
    if not current_code:
        return {
            "returncode": -1,
            "stderr": "No executable string passed.",
            "errors": "No executable string passed.",
            "failure_type": "empty_code",
            "repairable_by_code_change": True,
            "log": ["Sandbox evaluation error: Script target is empty."],
        }

    pre_validation = validate_generated_code(current_code, library_name="", documentation_context="", requirements="")
    if not pre_validation.get("passed"):
        message = "Pre-execution validation failed:\n" + "\n".join(f"- {x}" for x in pre_validation.get("issues", []))
        return {
            "stdout": "",
            "stderr": message,
            "returncode": -1,
            "execution_result": {
                "stdout": "",
                "stderr": message,
                "returncode": -1,
                "failure_type": "validation_error",
                "missing_module": None,
                "install_hint": "",
                "repairable_by_code_change": True,
            },
            "errors": message,
            "failure_type": "validation_error",
            "missing_module": None,
            "install_hint": "",
            "repairable_by_code_change": True,
            "log": [
                "Pre-execution validation rejected the generated code before subprocess execution.",
                *pre_validation.get("issues", [])[:3],
            ],
        }

    metrics = run_isolated_python_script(current_code, timeout_seconds=timeout_seconds)
    log_messages = [f"Sandbox compiling pass finished. Return code: {metrics['returncode']}"]

    stderr = metrics.get("stderr", "")
    if metrics.get("failure_type") == "missing_dependency":
        stderr = (
            f"DEPENDENCY_ERROR: {stderr}\n\n"
            "Do not send this to the repair agent. Tell the user to install the missing package first."
        )
        log_messages.append("Missing dependency detected. Aborting repair trigger.")

    return {
        "stdout": metrics.get("stdout", ""),
        "stderr": stderr,
        "returncode": metrics.get("returncode"),
        "execution_result": {
            "stdout": metrics.get("stdout", ""),
            "stderr": stderr,
            "returncode": metrics.get("returncode"),
            "failure_type": metrics.get("failure_type"),
            "missing_module": metrics.get("missing_module"),
            "install_hint": metrics.get("install_hint", ""),
            "repairable_by_code_change": metrics.get("repairable_by_code_change"),
        },
        "errors": stderr if metrics.get("returncode") != 0 else None,
        "failure_type": metrics.get("failure_type"),
        "missing_module": metrics.get("missing_module"),
        "install_hint": metrics.get("install_hint", ""),
        "repairable_by_code_change": metrics.get("repairable_by_code_change"),
        "log": log_messages,
    }
