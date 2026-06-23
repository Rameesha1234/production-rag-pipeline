# Production RAG Pipeline with Full Evaluation Suite

> **Resume Project #2 of 5** — Enterprise-grade RAG with hybrid search, re-ranking, query decomposition, automated RAGAS evaluation, CI/CD, and Grafana dashboards.

---

## What it does

| Feature | Detail |
|---|---|
| **Multi-source ingestion** | PDFs, URLs, Notion pages, CSV files |
| **Hybrid search** | Dense (Qdrant vectors) + sparse (BM25) fused with RRF |
| **Re-ranking** | Cross-encoder re-scores top candidates before LLM sees them |
| **Query decomposition** | Complex questions split into sub-questions automatically |
| **RAGAS evaluation** | Faithfulness · Answer Relevancy · Context Precision · Context Recall |
| **CI/CD** | GitHub Actions runs the eval suite on every pull request |
| **Grafana dashboard** | Metric scores over time with threshold-breach alerts |
| **LangSmith tracing** | Every RAG call is fully traced for debugging |

---

## Architecture

```
Documents (PDF / URL / Notion / CSV)
        │
        ▼
┌─────────────────┐
│ Document Loader │  ← chunk + stamp with UUID
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│            Qdrant Vector DB         │  ← dense index
│            BM25 In-memory Index     │  ← sparse index
└────────────────┬────────────────────┘
                 │
         ┌───────▼────────┐
         │  Hybrid Search  │  ← RRF fusion
         └───────┬────────┘
                 │
         ┌───────▼────────┐
         │   Cross-Encoder │  ← re-rank top 20
         │    Re-ranker    │
         └───────┬────────┘
                 │
    ┌────────────▼────────────┐
    │  Query Decomposer (LLM) │  ← sub-questions for complex queries
    └────────────┬────────────┘
                 │
         ┌───────▼────────┐
         │  Claude (LLM)  │  ← grounded answer generation
         └───────┬────────┘
                 │
    ┌────────────▼────────────┐
    │   RAGAS Evaluator       │  ← 4 metrics → JSON + Prometheus
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │ Grafana Dashboard       │  ← trends + regression alerts
    └─────────────────────────┘
```

---

## Quick start

### 1. Clone & install
```bash
git clone https://github.com/YOUR_USERNAME/rag-pipeline.git
cd rag-pipeline
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Fill in ANTHROPIC_API_KEY, OPENAI_API_KEY, LANGCHAIN_API_KEY
```

### 3. Start the local stack (Qdrant + Prometheus + Grafana)
```bash
docker compose up -d
```

### 4. Run the demo
```bash
python demo.py
```

### 5. Open Grafana
Go to [http://localhost:3000](http://localhost:3000) (admin / admin) and open the **RAG Pipeline** dashboard.

---

## Project structure

```
rag-pipeline/
├── src/
│   ├── pipeline.py                  ← main orchestrator
│   ├── ingestion/
│   │   └── document_loader.py       ← PDF · URL · Notion · CSV
│   ├── retrieval/
│   │   ├── hybrid_search.py         ← Qdrant + BM25 + RRF
│   │   ├── reranker.py              ← cross-encoder re-ranking
│   │   └── query_decomposer.py      ← LLM-based decomposition
│   └── evaluation/
│       └── ragas_evaluator.py       ← RAGAS + Prometheus push
├── tests/
│   └── test_rag_evaluation.py       ← CI evaluation tests
├── .github/
│   └── workflows/
│       └── rag_eval.yml             ← GitHub Actions pipeline
├── grafana/
│   └── dashboards/
│       └── rag_metrics.json         ← pre-built Grafana dashboard
├── configs/
│   ├── prometheus.yml
│   ├── alerts.yml                   ← regression alert rules
│   └── grafana_datasource.yml
├── data/
│   └── sample_docs/
│       └── rag_knowledge.csv
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── demo.py
```

---

## Ingest your own documents

```python
from src.pipeline import ProductionRAGPipeline

rag = ProductionRAGPipeline(collection_name="my_docs")

rag.ingest([
    {"type": "pdf",    "path": "reports/Q4_2024.pdf"},
    {"type": "url",    "url": "https://docs.mycompany.com/api"},
    {"type": "notion", "page_id": "abc123"},
    {"type": "csv",    "path": "data/faq.csv", "content_col": "answer"},
])

result = rag.query("What were Q4 revenue drivers?")
print(result["answer"])
```

---

## CI/CD — how the eval pipeline works

Every pull request triggers this GitHub Actions workflow:

```
lint → unit-tests → ragas-evaluation → comment-scores-on-PR
```

The RAGAS step:
1. Starts a Qdrant container via Docker service
2. Ingests the golden knowledge base
3. Runs the 5-question golden QA set through the pipeline
4. Evaluates with RAGAS against the 4 metrics
5. **Fails the PR** if any score drops below threshold
6. Posts a score table as a PR comment
7. Uploads the JSON report as a build artifact

---

## RAGAS thresholds (configurable in `ragas_evaluator.py`)

| Metric | Threshold | What it catches |
|---|---|---|
| Faithfulness | ≥ 0.80 | Hallucinations |
| Answer Relevancy | ≥ 0.75 | Off-topic answers |
| Context Precision | ≥ 0.70 | Noisy retrieval |
| Context Recall | ≥ 0.70 | Missing relevant chunks |

---

## Interview talking points

- **"How do you know your RAG isn't hallucinating?"** → Point to faithfulness scores in the Grafana dashboard tracked over every deployment.
- **"How does hybrid search help?"** → Dense embeddings handle synonyms/concepts; BM25 handles exact keywords. RRF fusion consistently beats either alone — especially for domain-specific terms.
- **"Why re-rank?"** → Bi-encoders embed query and doc independently (fast but imprecise). Cross-encoders see both together and score much better relevance — acceptable latency when only scoring 20 candidates.
- **"What happens when RAG quality regresses?"** → GitHub Actions fails the PR, Grafana fires an alert, the on-call engineer gets notified via Alertmanager.

---

## Tech stack

`LangChain` · `Qdrant` · `Claude API (Anthropic)` · `RAGAS` · `LangSmith` · `GitHub Actions` · `Grafana` · `Prometheus` · `sentence-transformers` · `BM25`
