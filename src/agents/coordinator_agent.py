import ast
import asyncio
import json
from typing import Any, AsyncIterator

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from src.config.config import MAX_REPAIR_ATTEMPTS, OPENAI_API_KEY, OPENAI_MODEL_NAME
from src.tools.rag_tools import infer_library_name_from_query, save_solution_to_long_term_chroma

from src.agents.rag_agent import run_rag_agent
from src.agents.research_agent import run_research_agent
from src.agents.repair_agent import run_repair_agent
from src.agents.execution_agent import run_execution_agent
from src.agents.code_agent import run_code_agent


class AgentServiceOrchestrator:
    def __init__(self) -> None:
        self.executor = self._build_react_executor()

    def _build_react_executor(self):
        if not OPENAI_API_KEY:
            self._startup_error = "OPENAI_API_KEY is not configured. Add it to .env before running the assistant."
            return None
        self._startup_error = ""

        try:
            from langchain_classic.agents import AgentExecutor, create_openai_tools_agent
            from langchain_classic.memory import ConversationBufferWindowMemory
        except ImportError:
            from langchain.agents import AgentExecutor, create_openai_tools_agent 
            from langchain.memory import ConversationBufferWindowMemory

        memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            k=5,
            output_key="output",
        )

        tools = [
            run_rag_agent,
            run_research_agent,
            run_code_agent,
            run_execution_agent,
            run_repair_agent,
            save_solution_to_long_term_chroma,
        ]

        llm = ChatOpenAI(model=OPENAI_MODEL_NAME, api_key=OPENAI_API_KEY, temperature=0)

        system_instructions = f"""
        You are the Master Coordinator Agent overseeing a team of specialized software engineering sub-agents.
        Your job is to route requests to the correct agent tool based on ReAct loop execution.

        TOOL CONTRACTS:
        1. run_rag_agent(query: str, library_name: str = ""):
           Searches local ChromaDB documentation. Always call it first for library/framework questions.
        2. run_research_agent(query: str, library_name: str = "", max_results: int = 3):
           Searches the web and deep-indexes full page text to ChromaDB. If you call this, call run_rag_agent again after it.
        3. run_code_agent(requirements: str, documentation_context: str = "", memory_context: str = "", library_name: str = ""):
           Generates Python code using the documentation context and library focus.
        4. run_execution_agent(current_code: str, timeout_seconds: int = 10):
           Executes Python code and returns stdout, stderr, returncode, failure_type, and repairability.
        5. run_repair_agent(current_code: str, stderr: str, documentation_context: str = ""):
           Repairs code only when execution_result.repairable_by_code_change is true.
        6. save_solution_to_long_term_chroma(user_question: str, final_code: str, insights: str):
           Saves only a successfully verified solution.

        COORDINATION FLOW POLICIES:
        - First identify the library/framework focus from either the explicit "Library Focus" line, the current query, or recent chat history.
        - Always pass that same library_name to run_rag_agent and run_research_agent. Do not omit it when a library is known.
        - Never use documentation context from an unrelated library. Example: Haystack docs must not be used to answer a LangGraph question.
        - Conceptual questions: RAG first. If local RAG is weak, use web research, then RAG again with the same library_name. Summarize sources. Do not generate or execute code unless the user asks for code.
        - Coding questions: RAG first, web fallback if needed, RAG again with the same library_name, then generate code. When calling run_code_agent, requirements must be the full user request, documentation_context must be the full context string returned by the latest run_rag_agent, and library_name must be the same library focus.
        - If run_research_agent was used, you must call run_rag_agent again before run_code_agent or before final source-grounded explanation.
        - After code generation, run_code_agent performs a small deterministic validation. Then immediately execute the exact code with run_execution_agent. Do not shorten the RAG context into a title before passing it to run_code_agent.
        - If run_execution_agent returns failure_type='validation_error', call run_repair_agent with the full stderr and the same documentation_context, then execute the repaired code.
        - If execution fails and the execution result contains failure_type='missing_dependency' or stderr contains 'DEPENDENCY_ERROR', do not invoke run_repair_agent. Tell the user which dependency is missing and give the generated code.
        - If execution fails and repairable_by_code_change is true, run run_repair_agent and execute the repaired code. Try at most {MAX_REPAIR_ATTEMPTS} repair attempts.
        - On success, call save_solution_to_long_term_chroma before the final answer.
        - Never fabricate execution results. If code was not executable because of dependencies, state that clearly.
        - Keep answers in English.
        """

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_instructions),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

        agent = create_openai_tools_agent(llm, tools, prompt)
        return AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors=True,
            memory=memory,
            max_iterations=18,
            return_intermediate_steps=True,
        )

    def draw_mermaid(self) -> str:
        return (
            "[User Input Query]\n"
            "       │\n"
            "       ▼\n"
            "[Master Coordinator Agent (ReAct Loop Executor)]\n"
            "       │\n"
            "       ├─► [run_rag_agent] (ChromaDB Index Check)\n"
            "       ├─► [run_research_agent] (Deep HTML Crawler & Indexer)\n"
            "       ├─► [run_code_agent] (Python Script Composer)\n"
            "       ├─► [run_execution_agent] (Sandboxed Process Runner)\n"
            "       ├─► [run_repair_agent] (Traceback Troubleshooting Engine)\n"
            "       └─► [save_solution_to_long_term_chroma] (Permanent Memory Vector Storage)\n\n"
            "Policy: RAG first → web fallback → RAG retry → code → execute → repair up to 3 times → save on success."
        )

    def ask(self, query: str, library_name: str = "") -> dict[str, Any]:
        if self.executor is None:
            raise RuntimeError(getattr(self, "_startup_error", "Agent executor could not be initialized."))
        effective_library = library_name or infer_library_name_from_query(query)
        user_input_payload = f"Library Focus: {effective_library}\nQuery: {query}" if effective_library else query
        return self.executor.invoke({"input": user_input_payload})

    async def ask_stream(self, query: str, library_name: str = "") -> AsyncIterator[dict[str, Any]]:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, lambda: self.ask(query, library_name))

        intermediate_steps = response.get("intermediate_steps", []) or []
        for item in intermediate_steps:
            try:
                action, observation = item
                node_key = getattr(action, "tool", "unknown_tool")
                tool_input = getattr(action, "tool_input", {})
            except Exception:
                node_key = "unknown_tool"
                tool_input = {}
                observation = item

            obs_dict: dict[str, Any] = {}
            if isinstance(observation, dict):
                obs_dict = observation
            elif isinstance(observation, str):
                try:
                    obs_dict = json.loads(observation)
                except Exception:
                    try:
                        parsed = ast.literal_eval(observation)
                        obs_dict = parsed if isinstance(parsed, dict) else {"log": [str(parsed)]}
                    except Exception:
                        obs_dict = {"log": [observation]}
            else:
                obs_dict = {"log": [str(observation)]}

            yield {
                node_key: {
                    "tool_input": tool_input,
                    "log": obs_dict.get("log", [f"Agent invoked tool [{node_key}]."]),
                    "rag_strong": obs_dict.get("rag_strong"),
                    "used_web": obs_dict.get("used_web"),
                    "ingested_urls": obs_dict.get("ingested_urls"),
                    "execution_result": obs_dict.get("execution_result"),
                    "errors": obs_dict.get("errors"),
                    "current_code": obs_dict.get("current_code"),
                    "validation": obs_dict.get("validation"),
                    "contexts": obs_dict.get("contexts"),
                    "final_answer": None,
                }
            }
            await asyncio.sleep(0.03)

        yield {
            "final_coordinator_resolution": {
                "log": ["ReAct workflow completed."],
                "final_answer": response.get("output", "Processing cycles concluded without response."),
            }
        }


agent_service = AgentServiceOrchestrator()
