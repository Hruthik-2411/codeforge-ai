# CodeForge AI

**A Multi-Agent AI Platform for Software Engineering**

CodeForge AI takes a plain-text software project idea and produces a complete, structured engineering blueprint using six collaborating AI agents orchestrated by LangGraph.

---

## What It Does

You provide a project idea like:

> "Build a food delivery platform called QuickEats where users can browse restaurants, place orders, and track delivery in real time."

Six AI agents collaborate and produce:

- **Execution Plan** — task graph with dependencies
- **Requirements** — functional, non-functional, constraints, ambiguities
- **System Architecture** — style, components, tech stack, scalability, security
- **Database Schema** — tables, columns, types, relationships, indexes
- **REST API Design** — endpoints, auth, rate limiting, versioning
- **Review Report** — cross-validation findings with consistency score

All outputs are Pydantic-validated structured JSON — not prose summaries.

---

## Pipeline Flow

```
User input (project idea)
        ↓
Supervisor node (LangGraph entry point)
        ↓
Planner agent      →  ExecutionPlan     (task graph + complexity)
        ↓
Requirement agent  →  Requirements      (FR + NFR + constraints)
        ↓
Architecture agent →  Architecture      (style + components + tech stack)
        ↓
Database agent     →  DatabaseSchema    (tables + columns + relationships)
        ↓
API Design agent   →  APIDesign         (endpoints + auth + rate limiting)
        ↓
Reviewer agent     →  ReviewReport      (consistency score + findings)
        ↓
Structured JSON blueprint + Markdown and HTML report
```

Each agent:
1. Reads relevant fields from the shared PipelineState
2. Retrieves relevant context from Qdrant (RAG)
3. Calls Groq (llama-3.3-70b-versatile) with a structured prompt
4. Validates the response against a Pydantic schema
5. Retries with exact error feedback if validation fails
6. Writes validated output back to shared state

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Agent orchestration | LangGraph 0.1.x |
| LLM inference | Groq API — llama-3.3-70b-versatile |
| LLM tooling | LangChain |
| Structured output | Pydantic v2 JSON schema enforcement |
| Vector database | Qdrant (local binary) |
| Embeddings | BAAI/bge-base-en-v1.5 (768-dim) |
| Load testing | asyncio + custom metrics engine |
| Language | Python 3.13 |

---

## Project Structure

```
codeforge-ai/
├── agents/
│   ├── base_agent.py        ← shared LLM call, retry logic, metrics
│   ├── supervisor.py        ← LangGraph graph definition
│   ├── planner.py
│   ├── requirement.py
│   ├── architecture.py
│   ├── database.py
│   ├── api_design.py
│   └── reviewer.py
├── rag/
│   ├── embedder.py          ← BAAI/bge-base-en-v1.5 wrapper
│   ├── store.py             ← Qdrant collection management
│   └── retriever.py         ← query + context builder
├── schemas/
│   ├── pipeline_state.py    ← LangGraph TypedDict shared state
│   └── artifacts.py         ← Pydantic output models for all 6 agents
├── load_testing/
│   ├── metrics.py           ← RunMetrics, MetricsAggregator
│   ├── evaluator.py         ← composite quality scoring
│   └── runner.py            ← asyncio concurrent pipeline runner
├── knowledge_base/
│   └── docs/
│       ├── architecture_patterns.txt
│       ├── database_design.txt
│       ├── api_design_best_practices.txt
│       ├── security_best_practices.txt
│       └── scalability_patterns.txt
├── reports/                 ← pipeline run outputs land here
├── config.py
├── pipeline.py              ← single run entry point
├── run_load_test.py         ← load test entry point
├── ingest_knowledge.py      ← RAG ingestion script
├── generate_report.py       ← Markdown + HTML report generator
├── requirements.txt
└── .env
```

---

## Setup

### Prerequisites

- Python 3.11+
- Qdrant binary running locally (download from github.com/qdrant/qdrant/releases)
- Groq API key — free at console.groq.com

### 1. Install dependencies

```powershell
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION=codeforge_knowledge
```

### 3. Start Qdrant

Open a separate terminal and run:

```powershell
cd C:\qdrant
.\qdrant.exe
```

Keep this terminal open while using the pipeline.

### 4. Ingest the knowledge base

Run once to populate Qdrant with domain knowledge:

```powershell
python ingest_knowledge.py
```

### 5. Run the pipeline

```powershell
python pipeline.py
```

### 6. Generate the report

```powershell
python generate_report.py
```

Opens a Markdown and HTML report from the latest pipeline run.

---

## Sample Output

Single pipeline run on QuickEats food delivery platform:

| Agent | Duration | Output Tokens |
|-------|----------|---------------|
| Planner | 1961ms | 385 |
| Requirement | 1841ms | 443 |
| Architecture | 2151ms | 611 |
| Database | 13751ms | 1750 |
| API Design | 24446ms | 1148 |
| Reviewer | 16280ms | 442 |
| **Total** | **87s** | **4779** |

Output quality from Reviewer agent:
- Consistency score: 0.70 / 1.0
- 10 functional requirements, 5 non-functional requirements
- 5-component microservices architecture with justified tech stack
- 5-table PostgreSQL schema with typed columns and indexes
- 10 REST API endpoints with auth and rate limiting
- 5 review findings: 1 critical, 2 warnings, 2 suggestions

---

## Load Testing

The system includes a concurrent load testing engine built with asyncio. It fires N pipeline runs simultaneously and measures per-agent p50/p95/p99 latency, throughput, success rate under load, and quality score degradation vs concurrency level.

```powershell
python run_load_test.py --concurrency 1 5 10
```

---

## Key Design Decisions

**LangGraph state machine** — agents never call each other directly. All communication flows through the shared PipelineState TypedDict. Adding a new agent requires zero changes to existing agents.

**Pydantic schema enforcement** — every agent output is validated at the field level. On failure, the exact ValidationError message is fed back to the LLM as a correction instruction. Three attempts handles 99% of real-world schema violations.

**RAG with Qdrant** — before every LLM call, the agent queries Qdrant for the top-3 most semantically relevant knowledge chunks using HNSW approximate nearest neighbour search on 768-dimensional BAAI embeddings. Retrieved context grounds decisions in domain knowledge rather than LLM training data alone.

**Graceful degradation** — RAG failure never crashes the pipeline. Agent continues without context. Agent LLM failure logs to state["errors"] and the pipeline continues with remaining agents.

---

## Author

**Palivela Sai Hruthik**
B.Tech AI/ML — Amrita Vishwa Vidyapeetham
