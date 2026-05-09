# Mega AI Multi-Agent System

A containerized, production-grade multi-agent orchestration system with dynamic routing, self-improving evaluation loops, and adversarial robustness.

## Configuration & LLM Setup

The system is model-agnostic and can be configured to use local or cloud-based LLMs.

### Option 1: Local LLM (Default)
*   **LM Studio:** Start the local server at `http://localhost:1234/v1`.
*   **Default `.env`:**
    ```env
    OPENAI_API_BASE=http://host.docker.internal:1234/v1
    OPENAI_API_KEY=not-needed
    MODEL_NAME=qwen3-32b-instruct
    ```

### Option 2: Cloud-Based LLMs (OpenAI, etc.)
To use cloud providers, update your `.env` file accordingly:

*   **OpenAI:**
    ```env
    OPENAI_API_BASE=https://api.openai.com/v1
    OPENAI_API_KEY=your_openai_api_key_here
    MODEL_NAME=gpt-4o
    ```
*   **Anthropic / Others:** This project uses the OpenAI-compatible interface via LangChain. For non-OpenAI providers, you can use proxies like LiteLLM or update the `BaseAgent` initialization to use specific LangChain providers.

## Local Tools Guide

The system includes four built-in tools that execute in isolated or controlled environments:

1.  **Web Search Stub:** Simulates a structured search engine return. It provides consistent, schema-valid data for testing multi-hop retrieval without requiring an external API key.
2.  **Python Sandbox:** Executes Python snippets locally using the host's interpreter (scoped via `subprocess`). 
    *   *Usage:* "Calculate the first 10 primes using Python."
    *   *Security Note:* This is for development; production requires gVisor or Lambda isolation.
3.  **SQL Lookup:** Converts natural language to real SQL queries and executes them against the project's internal PostgreSQL database.
    *   *Usage:* "Show me the last 5 completed jobs."
    *   *Constraint:* Restricted to `SELECT` queries for safety.
4.  **Self-Reflection:** A meta-tool that allows an agent to re-read its own session history to identify contradictions or logical errors before the Synthesis phase.

## Accessing the Dashboard

```text
                   ┌─────────────────────┐
                   │     Frontend/UI     │
                   │ (SSE Streaming View)│
                   └──────────┬──────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │      FastAPI        │
                   │    (API Gateway)    │
                   └──────────┬──────────┘
                              │
                ┌─────────────┴─────────────┐
                ▼                           ▼
      ┌─────────────────┐        ┌─────────────────┐
      │  Redis Queue    │        │ PostgreSQL DB   │
      │(Celery Worker)  │        │ (Logs / Traces) │
      └────────┬────────┘        └─────────────────┘
               │
               ▼
      ┌──────────────────────────────┐
      │      LangGraph Runtime       │
      │(Shared Context State Machine)│
      └────────────┬─────────────────┘
                   │
     ┌─────────────┼─────────────┐
     ▼             ▼             ▼
┌────────┐   ┌──────────┐   ┌──────────┐
│Decomp  │   │Retrieval │   │Critique  │
│Agent   │   │Agent     │   │Agent     │
└────────┘   └──────────┘   └──────────┘
                   │
                   ▼
             ┌──────────┐
             │Synthesis │
             │Agent     │
             └──────────┘
```

## Agent Decision Boundaries

*   **Master Orchestrator:** Uses `LangGraph` for state-driven routing. It mediates all handoffs via a `SharedContext` object, ensuring agents never communicate directly.
*   **Decomposition Agent:** Specializes in breaking down complex or ambiguous queries into a directed acyclic graph (DAG) of sub-tasks.
*   **Retrieval Agent:** Implements multi-hop reasoning by combining `WebSearch` and `SQLLookup` before synthesizing initial findings with citations.
*   **Critique Agent:** Acts as a quality gate, assigning confidence scores and flagging specific spans of text for contradictions.
*   **Synthesis Agent:** The final resolver. It merges all outputs, resolves critique flags, and produces a provenance-mapped answer.
*   **Compression Agent:** Automatically triggered by the `ContextBudgetManager` when tokens are low, performing lossless compression on technical data and lossy compression on reasoning filler.

## Self-Improving Loop

The system features an auditable prompt optimization loop:
1.  **Evaluation:** Runs 15 baseline, ambiguous, and adversarial cases.
2.  **Analysis:** A Meta-Optimizer identifies the worst-performing prompts using multi-dimensional scoring.
3.  **Proposal:** Proposes prompt rewrites with justification and a unified diff.
4.  **Human-in-the-Loop:** Requires manual approval via a dedicated endpoint before being stored in the database.
5.  **Validation:** Allows re-running evaluations on previously failed cases to measure performance delta.

## Known Limitations & Honest Assessment

*   **LLM Hallucinations:** While the Critique agent catches many errors, it is still subject to the underlying model's knowledge gaps.
*   **SQL Safety:** Current `SQLLookup` uses basic string filtering; a production system would require a more robust, permissioned read-only connection or an ORM-based abstraction.
*   **Compression Latency:** The automated compression step adds a turn to the LLM interaction, increasing latency for very long sessions.
*   **Task Graph Complexity:** Highly circular dependencies in the decomposition phase can occasionally confuse the orchestrator's simple DAG logic.

## Future Roadmap

*   **Multi-Modal Evaluation:** Incorporate image-based evidence into the retrieval and critique phases.
*   **Production Sandbox:** Replace the `subprocess` Python sandbox with gVisor or AWS Lambda for true multi-tenant isolation.
*   **Real-time Trace Visualization:** Implement a D3.js-based graph view in the frontend to visualize the live DAG execution.
*   **Multi-Objective Meta-Optimization:** Allow the optimizer to balance token cost vs. answer accuracy during prompt rewrites.
