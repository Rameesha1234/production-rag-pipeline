"""
Quick-start demo — runs the full pipeline end-to-end.
Run:  python demo.py
Needs: .env file with keys (copy .env.example → .env, fill in)
"""

from dotenv import load_dotenv
load_dotenv()

import sys
sys.path.insert(0, "src")

from pipeline import ProductionRAGPipeline
from evaluation.ragas_evaluator import RAGASEvaluator


def main():
    print("\n🚀  Production RAG Pipeline — Demo\n" + "=" * 50)

    # 1. Initialise pipeline
    rag = ProductionRAGPipeline(collection_name="demo")

    # 2. Ingest sample documents
    print("\n📥  Ingesting sample knowledge base …")
    n = rag.ingest([{
        "type": "csv",
        "path": "data/sample_docs/rag_knowledge.csv",
        "content_col": "content",
    }])
    print(f"    Stored {n} chunks.\n")

    # 3. Answer questions
    questions = [
        "What is Retrieval-Augmented Generation?",
        "How does hybrid search improve retrieval over just using embeddings?",
        "What metrics does RAGAS measure and why does each matter?",
    ]

    qa_pairs = []
    for q in questions:
        print(f"❓  {q}")
        result = rag.query(q, top_k=4, decompose=True)

        if result["sub_questions"] and len(result["sub_questions"]) > 1:
            print(f"    ↳ Decomposed into {len(result['sub_questions'])} sub-questions")

        print(f"💬  {result['answer'][:300]}{'…' if len(result['answer']) > 300 else ''}")
        print(f"📎  Sources: {', '.join(result['sources'][:2])}\n")

        qa_pairs.append({
            "question":     q,
            "answer":       result["answer"],
            "contexts":     result["contexts"],
            "ground_truth": result["answer"],  # self-eval for demo
        })

    # 4. Run RAGAS evaluation
    print("\n📊  Running RAGAS evaluation …")
    evaluator = RAGASEvaluator(results_dir="eval_results")
    report = evaluator.evaluate(qa_pairs)

    print("\n✅  Demo complete. Check eval_results/ for the JSON report.")
    print("    Start Grafana with:  docker compose up -d\n")


if __name__ == "__main__":
    main()
