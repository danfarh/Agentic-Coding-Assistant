import ast
import re
from typing import Any


def extract_imports_from_code(code: str) -> list[str]:
    imports: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return imports

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                imports.append(f"{module}.{alias.name}" if module else alias.name)

    return imports


def extract_import_like_terms_from_context(context: str) -> set[str]:
    terms: set[str] = set()
    context = context or ""

    patterns = [
        r"from\s+([a-zA-Z0-9_\.]+)\s+import\s+([a-zA-Z0-9_,\s]+)",
        r"import\s+([a-zA-Z0-9_\.]+)",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, context):
            if pattern.startswith("from"):
                module = match.group(1).strip()
                imported_names = [x.strip() for x in match.group(2).split(",")]
                for name in imported_names:
                    if name:
                        terms.add(f"{module}.{name}")
                        terms.add(module)
            else:
                terms.add(match.group(1).strip())

    return terms


def code_has_observable_action(code: str) -> bool:
    action_terms = [
        ".run(",
        ".invoke(",
        ".stream(",
        ".run_stream(",
        ".initiate_chat(",
        "asyncio.run(",
        "print(",
    ]
    return any(term in code for term in action_terms)


def validate_generated_code(
    code: str,
    library_name: str = "",
    documentation_context: str = "",
    requirements: str = "",
) -> dict[str, Any]:
    issues: list[str] = []
    suggestions: list[str] = []

    code = code or ""
    documentation_context = documentation_context or ""
    requirements = requirements or ""

    if not code.strip():
        issues.append("The generated code is empty.")
        suggestions.append("Generate a complete executable Python script.")
        return {"passed": False, "issues": issues, "suggestions": suggestions}

    try:
        ast.parse(code)
    except SyntaxError as exc:
        issues.append(f"The generated code has a syntax error: {exc}")
        suggestions.append("Regenerate syntactically valid Python code.")
        return {"passed": False, "issues": issues, "suggestions": suggestions}

    code_imports = extract_imports_from_code(code)
    context_imports = extract_import_like_terms_from_context(documentation_context)

    if context_imports:
        matched = []
        for imported in code_imports:
            if any(
                imported == ctx
                or imported.startswith(ctx + ".")
                or ctx.startswith(imported + ".")
                for ctx in context_imports
            ):
                matched.append(imported)

        if code_imports and not matched:
            issues.append(
                "The generated code imports modules that are not supported by the retrieved documentation context."
            )
            suggestions.append(
                "Regenerate the code using import paths and component names found in the retrieved documentation."
            )

    context_lower = documentation_context.lower()
    code_lower = code.lower()

    if "deprecated" in context_lower or "legacy" in context_lower or "migration" in context_lower:
        legacy_signals = ["deprecated", "legacy"]
        if any(signal in code_lower for signal in legacy_signals):
            issues.append("The generated code appears to use an API marked as deprecated or legacy in the documentation.")
            suggestions.append("Use the current API shown in the retrieved documentation.")

    if not code_has_observable_action(code):
        issues.append("The generated code does not appear to run or demonstrate the workflow.")
        suggestions.append("Add a run, invoke, stream, initiate_chat, or print step so the sample is testable.")

    return {
        "passed": not issues,
        "issues": issues,
        "suggestions": suggestions,
    }