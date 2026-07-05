import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

from src.config.config import PYTHON_EXECUTION_TIMEOUT

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_MISSING_MODULE_RE = re.compile(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]")


def extract_python_code(text: str) -> str:
    """Extracts the first fenced Python block; otherwise returns the raw text."""
    text = text or ""
    match = _CODE_BLOCK_RE.search(text)
    if match:
        return textwrap.dedent(match.group(1)).strip()
    return textwrap.dedent(text).strip()


def classify_execution_failure(stderr: str, returncode: int | None) -> dict[str, Any]:
    """Classifies common failures so dependency issues do not enter the repair loop."""
    stderr = stderr or ""
    if returncode == 0:
        return {
            "failure_type": None,
            "missing_module": None,
            "repairable_by_code_change": False,
            "install_hint": "",
        }

    missing = _MISSING_MODULE_RE.search(stderr)
    if missing:
        module_name = missing.group(1)
        top_level = module_name.split(".")[0].replace("_", "-")
        return {
            "failure_type": "missing_dependency",
            "missing_module": module_name,
            "repairable_by_code_change": False,
            "install_hint": f"Install the package that provides module '{module_name}', for example: pip install {top_level}",
        }

    if "SyntaxError" in stderr or "IndentationError" in stderr:
        return {
            "failure_type": "syntax_error",
            "missing_module": None,
            "repairable_by_code_change": True,
            "install_hint": "",
        }

    if "ImportError" in stderr:
        return {
            "failure_type": "import_error",
            "missing_module": None,
            "repairable_by_code_change": True,
            "install_hint": "",
        }

    if returncode == -1 and "Timeout" in stderr:
        return {
            "failure_type": "timeout",
            "missing_module": None,
            "repairable_by_code_change": True,
            "install_hint": "",
        }

    return {
        "failure_type": "runtime_error",
        "missing_module": None,
        "repairable_by_code_change": True,
        "install_hint": "",
    }


def run_isolated_python_script(code_string: str, timeout_seconds: int | None = None) -> dict[str, Any]:
    """
    Executes generated Python code in the operating-system temp directory.

    The temp file is intentionally not created under the project folder, because
    Uvicorn's reload watcher will restart the app when files change inside the
    project tree. This keeps the UI alive while code is being tested.
    """
    timeout_seconds = timeout_seconds or PYTHON_EXECUTION_TIMEOUT
    code_string = extract_python_code(code_string)

    with tempfile.TemporaryDirectory(prefix="py_agent_exec_") as temp_dir:
        temp_file_path = Path(temp_dir) / "solution.py"
        temp_file_path.write_text(code_string, encoding="utf-8")

        try:
            compile(code_string, str(temp_file_path), "exec")
            syntax_ok = True
            syntax_error = ""
        except SyntaxError as exc:
            syntax_ok = False
            syntax_error = f"{exc.__class__.__name__}: {exc}"

        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            result = subprocess.run(
                [sys.executable, str(temp_file_path)],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=env,
            )
            payload = {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
                "code": code_string,
                "timeout": timeout_seconds,
                "syntax_ok": syntax_ok,
                "syntax_error": syntax_error,
            }
        except subprocess.TimeoutExpired as exc:
            payload = {
                "stdout": exc.stdout or "",
                "stderr": f"Timeout Error: Execution engine exceeded limits of {timeout_seconds} seconds.",
                "returncode": -1,
                "code": code_string,
                "timeout": timeout_seconds,
                "syntax_ok": syntax_ok,
                "syntax_error": syntax_error,
            }

    payload.update(classify_execution_failure(payload["stderr"], payload["returncode"]))
    return payload
