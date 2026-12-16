# Incedo Enterprise Agentic AI Workflow

> **An end-to-end, production-oriented Agentic RAG system that interprets enterprise requests, routes across specialized knowledge domains, invokes external tools, self-verifies against hallucinations, incorporates Human-in-the-Loop (HITL) feedback, and benchmarks quality with RAGAS.**

🔗 **Live Deployment:** https://project-7-prabhsimratsingh.onrender.com/

---

## Table of Contents
- [1. Project Aim & Business Motivation](#1-project-aim--business-motivation)
- [2. Workflow Architecture](#2-workflow-architecture)
- [3. Core Concepts & Implemented Components](#3-core-concepts--implemented-components)
- [4. Evaluation Metrics & Benchmark Results](#4-evaluation-metrics--benchmark-results)
- [5. Tech Stack](#5-tech-stack)
- [6. Project Structure](#6-project-structure)
- [7. Getting Started](#7-getting-started)
- [8. Future Scope & Enterprise Roadmap](#8-future-scope--enterprise-roadmap)

---

## 1. Project Aim & Business Motivation

Standard "naive RAG" chatbots fail in real enterprise environments for four well-known reasons:
1. **Cross-Document Ambiguity:** Embedding closely related internal product or policy documents in a flat vector store pulls noisy chunks from the wrong domain.
2. **Static Knowledge Blindness:** Pure retrieval cannot compute leave balances, reason over current dates, or look up live external updates.
3. **Unchecked Hallucinations:** Without automated verification, LLMs confidently blend retrieved policies with fabricated details.
4. **Lack of Oversight & Accountability:** Enterprise workflows require structured outputs, source traceability, resilient error handling, and human sign-off before answers are finalized.

**Aim of this project:** Build a **governed, multi-agent enterprise workflow** (modeled for **Incedo**) that converts raw business queries into verified, structured, citation-backed responses—combining deterministic **LangGraph** state orchestration, **metadata-filtered Qdrant retrieval**, **tool execution**, **LLM-as-a-Judge faithfulness validation**, **SQLite-persisted HITL refinement**, and **quantitative RAGAS evaluation**.

---

## 2. Workflow Architecture

The entire lifecycle is orchestrated as a cyclic **LangGraph `StateGraph`** backed by `AgentState` (`src/models/state.py`).

### Workflow Graph
![Agentic AI Workflow Graph](docs/workflow_graph.png)

### Execution Flow Summary
1. **Intent Analysis (`analyse_user_query`)** → Classifies single primary intent (`hr`, `product`, `service`, `general`, `out_of_scope`), extracts entity (`target_name`), refines `search_query`, and incorporates prior HITL feedback if revising.
2. **Scope Routing (`route_query`)** → Immediately rejects `out_of_scope` requests (`handle_out_of_scope`) or system faults (`handle_error`) without wasting vector DB or LLM calls.
3. **Metadata-Filtered Retrieval (`retriever`)** → Queries Qdrant Cloud with dynamic payload filters and automatic 3-level fallback.
4. **Tool-Augmented Reasoning (`resolver` ↔ `tools`)** → Evaluates retrieved context and iteratively invokes external tools (`calculator`, `get_current_date`, `search_web`) via LangGraph `ToolNode`.
5. **Structured Output Packaging (`format_response`)** → Enforces the typed `AgentResponse` Pydantic contract (clean Markdown answer, `SourceCitation` list, `tools_used`, `confidence_score`).
6. **Hallucination Guardrail (`hallucination_check_node`)** → LLM-as-a-Judge verifies every factual claim strictly against retrieved chunks **and** tool outputs. Automatically retries (`retry_count < 2`) with corrective feedback if unsupported claims are detected.
7. **Human-in-the-Loop Gate (`human_review`)** → Pauses execution via LangGraph `interrupt()` and SQLite checkpointing. The reviewer can **Approve** (terminating cleanly at `END`) or **Reject with Feedback** (looping back to `analyse_user_query` to re-plan and re-retrieve).

---

## 3. Core Concepts & Implemented Components

### A. Multi-Agent Orchestration & Typed Contracts
* **State Management (`src/models/state.py`):** `AgentState` tracks `query`, `query_analysis`, `retrieved_docs`, `messages` (via `add_messages`), `agent_response`, `hallucination_check`, `retry_count`, `human_approved`, `feedback`, `error`, and `chat_history` (via `operator.add`).
* **Pydantic Schemas (`src/models/schema.py`):** Enforces strict I/O boundaries across nodes using `QueryAnalysis`, `SourceCitation`, `AgentResponse`, and `HallucinationCheck`.
* **Orchestrator Agent (`src/agents/orchestrator.py`):** Uses `ChatOpenAI(...).with_structured_output(QueryAnalysis, method="function_calling")` to classify requests into one domain, map exact product entities (e.g., `IncedoPay`, `Incedo DataXel`, `Incedo Lighthouse`, `Incedo Navigator`, `Incedo brAInspark`), optimize semantic search queries, and politely reject `out_of_scope` requests.

### B. Enterprise Knowledge Ingestion & Metadata-Filtered RAG
* **Corpus (`data/HR`, `data/Product`, `data/Service`):** 11 domain markdown documents covering HR policies (`HR_Policy.md`), 5 enterprise platforms (`IncedoPay`, `Incedo DataXel`, `Incedo Lighthouse`, `Incedo Navigator`, `Incedo brAInspark`), and 5 core services (`AI&Data`, `CyberSecurity`, `DigitalEngineering`, `ExperienceDesign`, `OperationsTransformation`).
* **Ingestion Pipeline (`src/rag/ingest.py`):**
  * Parses and strips YAML frontmatter (`extract_frontmatter`) so metadata (`product_name`) is indexed cleanly without polluting embeddings.
  * Splits documents using `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `overlap_size=200`, `add_start_index=True`), tagging every chunk with `category`, `source`, `product_name`, and `chunk_index`.
  * Embeds chunks via `openai/text-embedding-3-large` (3072-dim Cosine similarity) and batch-uploads (`batch_size=25`, `timeout=60`) to **Qdrant Cloud** (`incendo-collection`).
* **Metadata Filtering & 3-Tier Fallback (`src/rag/retriever.py`, `src/agents/retriever.py`):**
  * Uses Qdrant `KEYWORD` payload indexes on `metadata.category` and `metadata.product_name` to prevent cross-product retrieval contamination.
  * Implements cascading fallback if strict filters return empty results: `(category + product_name)` → `(category only)` → `(unfiltered broad search)`.

### C. Tool-Augmented Resolver Agent
* **External Tools (`src/tools/tools.py`, `src/tools/__init__.py`):**
  * `calculator`: Safe arithmetic evaluation (`eval` with restricted `__builtins__`) for leave/numeric calculations.
  * `get_current_date`: Live calendar awareness (`%A, %B %d, %Y`) for date-relative enterprise queries.
  * `search_web`: Live web search via `TavilyClient` (`max_results=3`) for external/company news queries.
* **LangGraph Tool Loop (`src/agents/resolver.py`, `src/agents/graph.py`):**
  * `resolver_node` invokes `bind_tools(ALL_TOOLS)` and connects to `ToolNode(ALL_TOOLS, handle_tool_errors=True)` via `route_after_resolver`, supporting both parallel and sequential multi-tool reasoning.
  * `format_response_node` extracts the draft answer, executed `ToolMessage` names, and retrieved chunks into `AgentResponse`—keeping prose clean of inline citation clutter while preserving full Markdown structure.

### D. Hallucination Guardrail (LLM-as-a-Judge)
* **Verification Node (`src/guardrails/hallucination_check.py`):**
  * Audits `agent_response.answer` against **two** approved evidence sources: formatted `retrieved_docs` **and** actual `ToolMessage` outputs (so computed numbers and live dates are never misclassified as hallucinations).
  * Outputs `HallucinationCheck(is_faithful, faithfulness_score, unsupported_claims, feedback)`.
* **Self-Correction Loop (`route_after_hallucination`):**
  * If `not is_faithful` or `faithfulness_score < settings.confidence_threshold` (`0.65`), increments `retry_count` and routes back to `resolver` with specific `unsupported_claims` feedback (capped at 2 retries before escalating to HITL with a low-confidence warning).

### E. Failure Handling & Observability
* **Centralized Logging (`src/utils/logging_config.py`):** Uniform timestamped logging across all agents, retrievers, and guardrails.
* **Resilient Boundaries:**
  * All LLM clients use `timeout=60`, `max_retries=3`, and `method="function_calling"` to tolerate proxy/provider hiccups.
  * `format_response_node` includes a deterministic fallback that builds `AgentResponse` directly from `draft_answer` and `retrieved_docs` if structured parsing fails transiently.
  * `search_web` catches Tavily errors gracefully; `retriever_node` catches Qdrant outages without crashing; `hallucination_check_node` returns a safe human-review fallback if the judge fails.
  * `route_query` and `route_after_resolver` check `state.get("error")` and direct unrecoverable failures cleanly to `handle_error_node` (`src/utils/error_handling_node.py`).

### F. Persistent Checkpointing, HITL & Interactive Streamlit UI
* **Non-Volatile Memory (`src/agents/graph.py`):** Uses LangGraph's `SqliteSaver` (`chatbot.db`) to persist full execution snapshots, `chat_history`, and paused `interrupt()` states across browser refreshes and server restarts.
* **HITL Gate (`src/guardrails/hitl.py`):** `human_review_node` suspends execution via `interrupt()`, presenting the answer and faithfulness score. Approval terminates cleanly; rejection records human feedback into `chat_history`, resets `retry_count`, and routes back to `analyse_user_query`.
* **Streamlit Application (`app.py`):**
  * Multi-thread sidebar (`get_all_threads()`), empty-chat prevention, and one-click persistent thread deletion (`delete_thread()`).
  * Live stage progress (`stream_mode="updates"` in `st.status`) followed by smooth post-verification word-by-word Markdown streaming.
  * Clean answer presentation with collapsed per-source citation dropdowns (revealing chunk excerpts only on click) plus Faithfulness & Tools metadata.

---

## 4. Evaluation Metrics & Benchmark Results

The pipeline is benchmarked offline via **`src/evaluation/ragas_eval.py`** and **`src/evaluation/metrics.py`** against **`src/evaluation/golden_dataset.json`** (14 curated Q&A pairs covering all 11 enterprise documents: 4 HR, 5 Product, 5 Service).

Results observed from [`src/evaluation/eval_summary.json`](src/evaluation/eval_summary.json):

### RAGAS Metrics
| Metric | Observed Score | What It Measures |
|---|---|---|
| **Faithfulness** | **0.9437** | Claims in generated answers grounded in retrieved contexts |
| **Context Precision (with Reference)** | **0.9491** | Proportion and ranking quality of relevant retrieved chunks |
| **Answer Relevancy** | **0.8896** | Alignment between generated answers and original user queries |
| **Context Recall** | **0.7143** | Completeness of retrieved chunks relative to ground-truth facts |

### Custom Operational & Agentic Metrics
| Metric | Observed Value |
|---|---|
| **Total Evaluated Queries** | `14` |
| **Intent Classification Accuracy** | `100.0%` (`1.0`) |
| **Hallucination Judge Pass Rate** | `92.86%` (`0.9286`) |
| **Average Judge Faithfulness Score** | `0.9814` |
| **Average Resolver Self-Confidence** | `0.97` |
| **Average End-to-End Latency** | `17.94s` |
| **Unhandled Error Rate** | `0.0%` (`0` errors) |

> **Key Engineering Insight:** High Faithfulness (`0.9437`), Context Precision (`0.9491`), and Intent Accuracy (`100%`) confirm that metadata filtering and judge guardrails work effectively, while Context Recall (`0.7143`) highlights clear headroom for **Hybrid Search** and **Reranking** (see Section 8).

---

## 5. Tech Stack

| Layer | Technology |
|---|---|
| **Orchestration & State Machine** | LangGraph (`StateGraph`, `ToolNode`, `interrupt`, `Command`) |
| **LLM & Embeddings** | `ChatOpenAI` + `OpenAIEmbeddings` routed via **OpenRouter** (`openai/gpt-6-luna`, `openai/text-embedding-3-large`) |
| **Vector Database** | Qdrant Cloud (`qdrant-client`, `langchain-qdrant`) |
| **Checkpointing / Persistence** | SQLite (`langgraph-checkpoint-sqlite` / `SqliteSaver`) |
| **External Tools** | Tavily Search (`tavily-python`), Python Safe Math Evaluator, `datetime` |
| **Data Validation & Config** | Pydantic v2, `pydantic-settings` |
| **Evaluation** | RAGAS (`Faithfulness`, `ResponseRelevancy`, `LLMContextPrecisionWithReference`, `LLMContextRecall`) + custom metrics |
| **Frontend UI** | Streamlit |

---

## 6. Project Structure

```textINCEDO-PROJECT/
├── app.py                              # Streamlit HITL chatbot UI with SQLite thread management
├── Dockerfile                          # Render-ready container setup (Python 3.12-slim + dynamic $PORT)
├── .dockerignore                       # Excludes secrets, local DBs, and non-runtime files from image
├── .gitignore                          # Excludes .env, local DBs, and private/scratch files from Git
├── README.md                           # Project documentation & benchmark report
├── requirements.txt                    # Lean production runtime dependencies
├── requirements-eval.txt               # Offline RAGAS evaluation dependencies
├── .env                                # Environment secrets (not committed)
├── chatbot.db                          # Local SQLite LangGraph checkpointer (not committed)
├── docs/
│   └── workflow_graph.png              # Exported LangGraph workflow diagram
├── data/
│   ├── HR/                             # HR_Policy.md
│   ├── Product/                        # 5 product knowledge bases with YAML frontmatter (local/gitignored)
│   └── Service/                        # 5 enterprise service knowledge bases (local/gitignored)
└── src/
    ├── main.py                         # CLI runner for testing the workflow
    ├── config/
    │   └── settings.py                 # Centralized Pydantic Settings (.env loader)
    ├── models/
    │   ├── schema.py                   # QueryAnalysis, SourceCitation, AgentResponse, HallucinationCheck
    │   └── state.py                    # LangGraph AgentState TypedDict
    ├── rag/
    │   ├── ingest.py                   # Frontmatter parsing, chunking, batched Qdrant ingestion
    │   └── retriever.py                # Qdrant client + metadata-filtered similarity search
    ├── tools/
    │   ├── __init__.py                 # Exports ALL_TOOLS
    │   └── tools.py                    # calculator, get_current_date, search_web
    ├── agents/
    │   ├── orchestrator.py             # analyze_user_query, route_query, handle_out_of_scope
    │   ├── retriever.py                # retriever_node with 3-tier fallback
    │   ├── resolver.py                 # resolver_node + format_response_node
    │   └── graph.py                    # Compiled StateGraph, SqliteSaver, thread helpers
    ├── guardrails/
    │   ├── hallucination_check.py      # LLM-as-a-Judge verification + retry router
    │   └── hitl.py                     # human_review_node (interrupt) + route_after_hitl
    ├── utils/
    │   ├── logging_config.py           # Standardized logger configuration
    │   └── error_handling_node.py      # Graceful error fallback node
    └── evaluation/
        ├── golden_dataset.json         # 14 ground-truth Q&A pairs across HR, Product, Service
        ├── metrics.py                  # Custom latency, intent, and judge metrics
        ├── ragas_eval.py               # Automated RAGAS + operational evaluation script
        └── eval_results.csv            # Per-query evaluation breakdown (local/gitignored)
        └── eval_summary.json           # Aggregate benchmark metrics
```

---

## 7. Getting Started

### 1. Environment Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Note: On Windows, `ragas` relies on `scikit-network`; Python 3.12 is recommended for prebuilt binary wheel compatibility.)*

Create a `.env` file in the root directory:
```env
OPENROUTER_API_KEY=your_openrouter_api_key
TAVILY_API_KEY=your_tavily_api_key
QDRANT_URL=https://your-qdrant-cluster-endpoint
QDRANT_API_KEY=your_qdrant_api_key
LANGSMITH_API_KEY=your_langsmith_api_key
```

### 2. Ingest Enterprise Documents into Qdrant
```powershell
python -m src.rag.ingest
```
*(Ensure Qdrant `KEYWORD` payload indexes exist on `metadata.category` and `metadata.product_name`.)*

### 3. Launch the Streamlit Application
```powershell
streamlit run app.py
```

### 4. Run Automated Evaluation
```powershell
# Quick smoke test on 2 questions
python -m src.evaluation.ragas_eval --limit 2

# Full 14-question benchmark
python -m src.evaluation.ragas_eval
```

---

## 8. Future Scope & Enterprise Roadmap

### Retrieval Quality Upgrades (Addressing `Context Recall: 0.7143`)
* **Cross-Encoder Reranking:** Retrieve a broader initial candidate set (`top_k = 20`) from Qdrant and apply a reranker (e.g., Cohere Rerank or `bge-reranker-large`) to select the top `5–7` highest-signal chunks—directly improving both Context Recall and Context Precision.
* **Hybrid Search (Dense + Sparse/BM25):** Combine semantic dense vectors (`text-embedding-3-large`) with sparse keyword vectors (BM25 / SPLADE in Qdrant) using Reciprocal Rank Fusion (RRF) so exact product codes, leave acronyms (`EL`, `SL`, `LWP`), and policy clause numbers are never missed.
* **Hierarchical / Parent-Document Chunking:** Index smaller child chunks for sharp vector matching while feeding larger parent sections to the Resolver so multi-part policy conditions stay intact.

### Enterprise Capabilities & Business Value
* **Financial 10-K Analytics & SQL Tool Integration:** Ingest the staged financial corpus (`data/Finance.pdf` / `Financial_Report.md`) as a 4th domain (`financial`) alongside a read-only SQL/tabular query tool for structured revenue, margin, and KPI analysis.
* **Multi-Intent Query Decomposition:** Extend `QueryAnalysis` to decompose compound requests (e.g., *"Compare IncedoPay and DataXel, and check our sick leave policy"*) into parallel sub-retrievals merged before resolution.
* **Role-Based Access Control (RBAC) & Document ACLs:** Attach access-level metadata tags (`department`, `role_level`) in Qdrant and filter retrieval dynamically based on authenticated employee identity so sensitive HR or executive data stays protected.
* **Production Service Deployment (FastAPI + Docker + PostgreSQL):** Expose the LangGraph workflow behind a containerized **FastAPI** microservice (with async endpoints, rate limiting, and `PostgresSaver` replacing local SQLite) for multi-user enterprise scale and integration into Slack / Microsoft Teams.
* **Observability, Caching & Cost Optimization:** Enable full **LangSmith** tracing for latency/token profiling, add **semantic caching** (Redis/Qdrant) for frequent HR queries, and route lightweight classification/judge steps to smaller fast models to cut end-to-end latency (`17.94s` → `< 5s`).
* **Continuous Active Learning from HITL Feedback:** Log approved vs. human-corrected responses into a curated feedback queue that automatically expands `golden_dataset.json` and surfaces knowledge base documentation gaps to HR/Product owners.
