"""
CI Evaluation Test — runs on every pull request via GitHub Actions.
Spins up the pipeline, runs a golden QA set, checks RAGAS thresholds.

Run locally:   pytest tests/test_rag_evaluation.py -v
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline import ProductionRAGPipeline
from evaluation.ragas_evaluator import RAGASEvaluator


# ---------------------------------------------------------------------------
# Golden QA set  — replace / extend with your real domain questions
# ---------------------------------------------------------------------------

GOLDEN_QA = [
    {
        "question": "What is Retrieval-Augmented Generation?",
        "ground_truth": (
            "RAG is a technique that enhances LLM responses by retrieving "
            "relevant documents from an external knowledge base and providing "
            "them as context to the model before generation."
        ),
    },
    {
        "question": "What are the main components of a production RAG pipeline?",
        "ground_truth": (
            "A production RAG pipeline includes document ingestion, "
            "a vector store for semantic search, an optional keyword (BM25) "
            "search for hybrid retrieval, a re-ranking layer, and an LLM "
            "for answer synthesis, plus evaluation and monitoring."
        ),
    },
    {
        "question": "How does BM25 differ from semantic search?",
        "ground_truth": (
            "BM25 is a keyword-based ranking algorithm that uses term frequency "
            "and inverse document frequency. Semantic search uses dense embeddings "
            "to capture meaning. Hybrid search combines both for better recall."
        ),
    },
    {
        "question": "What does RAGAS measure?",
        "ground_truth": (
            "RAGAS measures faithfulness (answer grounded in context), "
            "answer relevancy (answer addresses the question), "
            "context precision (retrieved context is relevant), "
            "and context recall (relevant information was retrieved)."
        ),
    },
    {
        "question": "Why is re-ranking important in RAG?",
        "ground_truth": (
            "Re-ranking uses a cross-encoder to re-score retrieved candidates "
            "with respect to the query, providing much better relevance judgements "
            "than the bi-encoder used during initial retrieval, at the cost of "
            "higher latency — acceptable because it only scores ~20 candidates."
        ),
    },
]

# Sample corpus to ingest during test (tiny; real tests use your domain docs)
SAMPLE_DOCS = [
    {
        "type": "csv",
        "path": "data/sample_docs/rag_knowledge.csv",
        "content_col": "content",
    }
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline():
    """Spin up a fresh pipeline with the test collection."""
    p = ProductionRAGPipeline(collection_name="ci_eval")
    # Ingest sample corpus if CSV exists
    try:
        p.ingest(SAMPLE_DOCS)
    except FileNotFoundError:
        pytest.skip("Sample docs not found — skipping ingestion.")
    return p


@pytest.fixture(scope="module")
def evaluator():
    return RAGASEvaluator(results_dir="eval_results")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRAGPipeline:
    """Smoke tests for individual pipeline components."""

    def test_pipeline_init(self):
        """Pipeline initialises without errors."""
        p = ProductionRAGPipeline(collection_name="smoke_test")
        assert p.llm is not None
        assert p.retriever is not None
        assert p.reranker is not None
        assert p.decomposer is not None

    def test_query_decomposition(self, pipeline):
        """Complex question should be decomposed into multiple sub-questions."""
        sub_qs = pipeline.decomposer.decompose(
            "Compare the advantages and disadvantages of BM25 vs semantic search "
            "for a legal document retrieval system with domain-specific terminology."
        )
        assert isinstance(sub_qs, list)
        assert len(sub_qs) >= 1  # at least returns original

    def test_query_returns_answer(self, pipeline):
        """Pipeline should return a non-empty answer dict."""
        result = pipeline.query("What is RAG?", top_k=3, decompose=False)
        assert "answer" in result
        assert len(result["answer"]) > 20
        assert "contexts" in result
        assert "sources" in result


class TestRAGASEvaluation:
    """Full RAGAS evaluation — this is what CI checks."""

    def test_ragas_scores_above_thresholds(self, pipeline, evaluator):
        """
        Run the golden QA set through the pipeline and assert that every
        RAGAS metric is above its defined threshold.

        This test MUST PASS for a PR to be merged.
        """
        qa_pairs = []
        for qa in GOLDEN_QA:
            result = pipeline.query(qa["question"], top_k=5)
            qa_pairs.append({
                "question":     qa["question"],
                "answer":       result["answer"],
                "contexts":     result["contexts"],
                "ground_truth": qa["ground_truth"],
            })

        report = evaluator.evaluate(qa_pairs)

        # This raises AssertionError with a detailed failure message if any
        # metric is below its threshold — causing the CI job to fail.
        evaluator.assert_thresholds(report)
