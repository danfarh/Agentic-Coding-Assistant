import json

from shiny import App, reactive, render, ui

from src.agents.coordinator_agent import agent_service
from src.tools.rag_tools import ingest_url, search_solutions

brand_css = """
.main-title {
    background: linear-gradient(90deg, #172033 0%, #315efb 100%);
    color: white;
    padding: 18px 22px;
    border-radius: 12px;
    margin-bottom: 18px;
}
.agent-card { border-left: 4px solid #315efb; padding-left: 12px; }
.small-muted { color: #667085; font-size: 0.9rem; }
pre { white-space: pre-wrap; }
"""

app_ui = ui.page_fillable(
    ui.head_content(ui.tags.style(brand_css)),
    ui.div(ui.h2("ReAct Multi-Agent Python Workspace", class_="main-title")),
    ui.page_sidebar(
        ui.sidebar(
            ui.h4("Configuration"),
            ui.input_text("library_name", "Library name", placeholder="e.g. haystack, pydantic-ai"),
            ui.input_text("docs_url", "Docs URL to ingest", placeholder="https://..."),
            ui.input_action_button("ingest_btn", "Ingest documentation", class_="btn-primary w-100"),
            ui.hr(),
            ui.h5("Workflow Policies"),
            ui.markdown(
                "1. Vector-first RAG workflow.  \n"
                "2. Deep HTML web crawling when local context is weak.  \n"
                "3. Sandboxed execution with missing-dependency detection.  \n"
                "4. Repair only when the error is repairable by code changes.  \n"
                "5. Pre-execution validation blocks clearly outdated API imports."
            ),
            ui.hr(),
            ui.output_text_verbatim("ingest_status"),
        ),
        ui.navset_card_underline(
            ui.nav_panel(
                "Assistant",
                ui.layout_columns(
                    ui.card(ui.chat_ui("chat"), full_screen=True),
                    ui.card(
                        ui.card_header("Agent Team Insights"),
                        ui.markdown(
                            "<div class='agent-card'>"
                            "**Coordinator**: ReAct engine router.<br>"
                            "**RAG**: High-threshold vector querying.<br>"
                            "**Research**: Deep HTML link crawling.<br>"
                            "**Code**: Context-aware script composing + API validation.<br>"
                            "**Execution**: Sandboxed OS python runner.<br>"
                            "**Repair**: Syntax/import/runtime fixers.<br>"
                            "</div>"
                        ),
                    ),
                    col_widths=(8, 4),
                ),
            ),
            ui.nav_panel(
                "Memory Search",
                ui.card(
                    ui.input_text("memory_query", "Search previous solutions"),
                    ui.input_action_button("memory_btn", "Search memory", class_="btn-outline-primary"),
                    ui.output_ui("memory_results"),
                ),
            ),
            ui.nav_panel(
                "Graph",
                ui.card(ui.card_header("Compiled Framework Architecture"), ui.output_text_verbatim("graph_mermaid")),
            ),
            title="Python System Dashboard",
        ),
    ),
)


def _json_block(value) -> str:
    try:
        return "```json\n" + json.dumps(value, ensure_ascii=False, indent=2)[:2500] + "\n```"
    except Exception:
        return "```text\n" + str(value)[:2500] + "\n```"


def _format_chunk(chunk: dict) -> str:
    lines: list[str] = []
    for node_name, update in chunk.items():
        if not isinstance(update, dict):
            continue
        lines.append(f"### Tool Step: `{node_name}`")
        if update.get("tool_input"):
            lines.append("**Input:**")
            lines.append(_json_block(update["tool_input"]))
        for key in ["log", "rag_strong", "used_web", "ingested_urls", "validation", "execution_result", "errors"]:
            if key in update and update[key] is not None:
                value = update[key]
                if key == "log" and isinstance(value, list):
                    lines.append("\n".join(f"- {x}" for x in value[-4:]))
                else:
                    lines.append(_json_block(value))
        if update.get("current_code"):
            code = str(update["current_code"])
            lines.append("**Current code:**")
            lines.append("```python\n" + code[:2500] + "\n```")
    return "\n".join(lines) + "\n\n"


def server(input, output, session):
    chat = ui.Chat(id="chat", messages=[])
    ingest_state = reactive.Value("No documentation ingested in this session yet.")
    memory_state = reactive.Value([])

    @reactive.Effect
    @reactive.event(input.ingest_btn)
    def _ingest_docs():
        url = (input.docs_url() or "").strip()
        library = (input.library_name() or "unknown").strip() or "unknown"
        if not url:
            ingest_state.set("Provide a documentation URL first.")
            return
        try:
            result = ingest_url(url=url, library_name=library)
            ingest_state.set(f"Indexed {result['chunk_count']} chunks for '{result['library_name']}' from {result['url']}.")
        except Exception as exc:
            ingest_state.set(f"Ingestion failed: {exc}")

    @output
    @render.text
    def ingest_status():
        return ingest_state.get()

    @reactive.Effect
    @reactive.event(input.memory_btn)
    def _search_memory():
        query = (input.memory_query() or "").strip()
        if not query:
            memory_state.set([])
            return
        memory_state.set(search_solutions(query=query, k=5))

    @output
    @render.ui
    def memory_results():
        results = memory_state.get()
        if not results:
            return ui.p("No memory results yet.", class_="small-muted")
        return ui.div(
            *[
                ui.card(
                    ui.card_header(f"Memory #{item['id']} — {item['created_at']}"),
                    ui.markdown(f"**Q:** {item['question']}"),
                    ui.markdown(item["final_answer"][:900]),
                    ui.tags.pre((item.get("final_code") or "")[:1200]),
                )
                for item in results
            ]
        )

    @output
    @render.text
    def graph_mermaid():
        try:
            return agent_service.draw_mermaid()
        except Exception as exc:
            return f"Could not draw framework workspace: {exc}"

    @chat.on_user_submit
    async def process_message():
        user_input = chat.user_input()
        library = (input.library_name() or "").strip()

        async def generate_response():
            try:
                async for chunk in agent_service.ask_stream(query=user_input, library_name=library):
                    if "final_coordinator_resolution" in chunk:
                        final = chunk["final_coordinator_resolution"].get("final_answer", "")
                        yield f"\n\n### 🏁 Final Resolution\n{final}"
                    else:
                        yield _format_chunk(chunk)
            except Exception as exc:
                yield f"\n**System Error during ReAct workflow execution:**\n```text\n{str(exc)}\n```"

        await chat.append_message_stream(generate_response())


app = App(app_ui, server)
