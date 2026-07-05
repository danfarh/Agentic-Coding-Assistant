import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parents[2]
if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "gpt-4o")

CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", str(BASE_DIR / "storage" / "chroma_db"))
WORKSPACE_DIR = os.getenv("WORKSPACE_DIR", str(BASE_DIR / "storage" / "workspace"))

REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "15"))
PYTHON_EXECUTION_TIMEOUT = int(os.getenv("PYTHON_EXECUTION_TIMEOUT", "10"))
MAX_REPAIR_ATTEMPTS = int(os.getenv("MAX_REPAIR_ATTEMPTS", "3"))
RAG_RELEVANCE_THRESHOLD = float(os.getenv("RAG_RELEVANCE_THRESHOLD", "0.55"))

DOCS_COLLECTION = os.getenv("DOCS_COLLECTION", "tech_documentation")
MEMORY_COLLECTION = os.getenv("MEMORY_COLLECTION", "historical_solutions")