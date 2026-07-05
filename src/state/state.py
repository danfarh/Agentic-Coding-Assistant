from typing import Optional, List

try:
    from langgraph.graph import MessagesState
except Exception:
    class MessagesState(dict):
        pass


class AgentState(MessagesState):
    current_code: Optional[str] = None
    stdout: Optional[str] = None
    stderr: Optional[str] = None
    returncode: Optional[int] = None
    iteration_count: int = 0
    max_iterations: int = 3
    rag_found: bool = False
    library_context: str = ""
    logs: List[str] = []
    final_answer: Optional[str] = None
