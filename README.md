
# Multi-Agent ReAct System

## Architecture

![Architecture](images/architecture.png)

---

## Project Description

This project is a Multi-Agent System based on ReAct design.

The system helps to answer user questions using different agents.
Each agent has a special role.

The system uses:
- RAG (Retrieval Augmented Generation)
- Web Research
- Code Generation
- Code Execution
- Auto Repair Loop
- Memory Storage

---

## Project structure

```text
py_agent_project_react_final_v4/
├── frontend/
│   └── app.py
├── src/
│   ├── agents/
│   │   ├── code_agent.py
│   │   ├── coordinator_agent.py
│   │   ├── execution_agent.py
│   │   ├── rag_agent.py
│   │   ├── repair_agent.py
│   │   └── research_agent.py
│   ├── config/
│   │   └── config.py
│   ├── state/
│   │   └── state.py
│   └── tools/
│       ├── code_validation_tools.py
│       ├── execution_tools.py
│       ├── rag_tools.py
│       └── research_tools.py
├── main.py
├── requirements.txt
└── .env.example
```

## System Architecture

The workflow is:

User → User Query → Coordinator Agent → Agents → Final Response

### Agents

- **RAG Agent**: Search in vector database (ChromaDB)
- **Research Agent**: Search internet and collect documents
- **Code Agent**: Generate Python code
- **Execution Agent**: Run the code in safe environment
- **Repair Agent**: Fix errors in code
- **Memory Agent**: Save useful results for future

---

## How to Run

### 1. Create environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Setup environment variables

```bash
cp .env.example .env
```

Add your API key in `.env`.

---

## Run Project

```bash
python main.py
```

---

## API Endpoints

- `/api/v1/ask` → ask question
- `/api/v1/ingest` → add documents
- `/api/v1/health` → system check

---

## Notes

- System uses ReAct loop
- System tries RAG first
- If no answer, system uses web research
- Then system generates code and executes it
- If error happens, system repairs code (max 3 times)
- Memory stores successful results
