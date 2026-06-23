"""
RAGAS Evaluation Suite
Measures faithfulness, answer relevancy, context precision, context recall.
Writes results to JSON + Prometheus push gateway for Grafana dashboards.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)


# Metrics used in every eval run
METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

# Score below which CI fails (adjust per your quality bar)
THRESHOLDS = {
    "faithfulness":       0.80,
    "answer_relevancy":   0.75,
    "context_precision":  0.70,
    "context_recall":     0.70,
}


class RAGASEvaluator:
    """
    Runs RAGAS evaluation over a set of QA pairs and their retrieved contexts.

    Usage:
        evaluator = RAGASEvaluator(results_dir="eval_results")
        report = evaluator.evaluate(qa_pairs)   # see evaluate() docstring
        evaluator.assert_thresholds(report)     # raises on regression
    """

    def __init__(self, results_dir: str = "eval_results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, qa_pairs: list[dict]) -> dict:
        """
        Run evaluation over qa_pairs.

        Each item in qa_pairs must have:
            {
                "question":   str,
                "answer":     str,          # LLM-generated answer
                "contexts":   list[str],    # retrieved chunks
                "ground_truth": str         # reference answer for recall metrics
            }

        Returns a dict of metric_name -> float score (0-1).
        """
        dataset = Dataset.from_list([
            {
                "question":     p["question"],
                "answer":       p["answer"],
                "contexts":     p["contexts"],
                "ground_truth": p["ground_truth"],
            }
            for p in qa_pairs
        ])

        print(f"[eval] Running RAGAS on {len(qa_pairs)} samples …")
        result = evaluate(dataset, metrics=METRICS)

        scores = {
            "faithfulness":      round(float(result["faithfulness"]),      4),
            "answer_relevancy":  round(float(result["answer_relevancy"]),  4),
            "context_precision": round(float(result["context_precision"]), 4),
            "context_recall":    round(float(result["context_recall"]),    4),
        }

        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "num_samples": len(qa_pairs),
            "scores": scores,
        }

        self._save_report(report)
        self._push_to_prometheus(scores)
        self._print_report(report)
        return report

    def assert_thresholds(self, report: dict) -> None:
        """
        Raise AssertionError listing every metric that missed its threshold.
        Called by CI to fail the pull request.
        """
        failures = []
        for metric, threshold in THRESHOLDS.items():
            score = report["scores"].get(metric, 0.0)
            if score < threshold:
                failures.append(
                    f"  {metric}: {score:.4f} < threshold {threshold}"
                )
        if failures:
            raise AssertionError(
                "RAGAS evaluation FAILED — metrics below threshold:\n"
                + "\n".join(failures)
            )
        print("[eval] ✅ All metrics passed thresholds.")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save_report(self, report: dict) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        path = self.results_dir / f"eval_{ts}.json"
        path.write_text(json.dumps(report, indent=2))
        print(f"[eval] Report saved → {path}")

    # ------------------------------------------------------------------
    # Prometheus push (optional — skip if PROMETHEUS_PUSHGATEWAY not set)
    # ------------------------------------------------------------------

    def _push_to_prometheus(self, scores: dict) -> None:
        gateway = os.environ.get("PROMETHEUS_PUSHGATEWAY", "")
        if not gateway:
            return
        try:
            from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
            registry = CollectorRegistry()
            for metric, value in scores.items():
                g = Gauge(
                    f"rag_{metric}",
                    f"RAG evaluation metric: {metric}",
                    registry=registry,
                )
                g.set(value)
            push_to_gateway(gateway, job="rag_evaluation", registry=registry)
            print(f"[eval] Metrics pushed to Prometheus gateway at {gateway}")
        except Exception as exc:
            print(f"[eval] Prometheus push skipped: {exc}")

    # ------------------------------------------------------------------
    # Pretty print
    # ------------------------------------------------------------------

    @staticmethod
    def _print_report(report: dict) -> None:
        print("\n" + "=" * 50)
        print("  RAGAS Evaluation Report")
        print(f"  Timestamp : {report['timestamp']}")
        print(f"  Samples   : {report['num_samples']}")
        print("-" * 50)
        for metric, score in report["scores"].items():
            threshold = THRESHOLDS.get(metric, 0)
            status = "✅" if score >= threshold else "❌"
            bar = "█" * int(score * 20)
            print(f"  {status} {metric:<22} {score:.4f}  {bar}")
        print("=" * 50 + "\n")
