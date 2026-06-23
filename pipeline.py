"""
Production RAG Pipeline - Main Orchestrator
Combines ingestion, hybrid search, re-ranking, and query decomposition.
"""

import os
from typing import Optional
from langchain_anthropic import ChatAnthropic
from langchain.schema import Document

from ingestion.document_loader import DocumentLoader
from retrieval.hybrid_search import HybridRetriever
from retrieval.reranker import Reranker
from retrieval.query_decomposer import QueryDecomposer


class ProductionRAGPipeline:
    """
    Enterprise-grade RAG pipeline with hybrid search, re-ranking,
    query decomposition, and full traceability via LangSmith.
    """

    def __init__(self, collection_name: str = "production_rag"):
        self.collection_name = collection_name

        # LLM (Claude via Anthropic API)
        self.llm = ChatAnthropic(
            model="claude-sonnet-4-6",
            anthropic_api_key=os.environ["ANTHROPIC_API_KEY"],
            max_tokens=2048,
        )

        # Core components
        self.loader = DocumentLoader()
        self.retriever = HybridRetriever(collection_name=collection_name)
        self.reranker = Reranker()
        self.decomposer = QueryDecomposer(llm=self.llm)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, sources: list[dict]) -> int:
        """
        Ingest documents from multiple source types.

        sources format:
            [{"type": "pdf",    "path": "doc.pdf"},
             {"type": "url",    "url": "https://..."},
             {"type": "notion", "page_id": "xxx"},
             {"type": "csv",    "path": "data.csv", "content_col": "text"}]

        Returns the total number of chunks stored.
        """
        all_docs: list[Document] = []
        for source in sources:
            docs = self.loader.load(source)
            all_docs.extend(docs)
            print(f"[ingest] Loaded {len(docs)} chunks from {source}")

        self.retriever.add_documents(all_docs)
        print(f"[ingest] Stored {len(all_docs)} chunks in '{self.collection_name}'")
        return len(all_docs)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        top_k: int = 5,
        decompose: bool = True,
    ) -> dict:
        """
        Answer a question using the full production RAG pipeline.

        Returns:
            {
                "answer":   str,
                "contexts": list[str],   # chunks fed to the LLM
                "sources":  list[str],   # metadata – file/url names
                "sub_questions": list[str] | None
            }
        """
        sub_questions = None

        # Step 1 – optional query decomposition for complex questions
        if decompose:
            sub_questions = self.decomposer.decompose(question)
            search_queries = sub_questions if sub_questions else [question]
        else:
            search_queries = [question]

        # Step 2 – hybrid retrieval across all sub-questions (deduped)
        candidate_docs: list[Document] = []
        seen_ids: set[str] = set()
        for q in search_queries:
            results = self.retriever.retrieve(q, top_k=top_k * 2)
            for doc in results:
                doc_id = doc.metadata.get("id", doc.page_content[:80])
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    candidate_docs.append(doc)

        # Step 3 – re-rank and trim to top_k
        ranked_docs = self.reranker.rerank(question, candidate_docs, top_k=top_k)

        # Step 4 – build context and call LLM
        context_str = "\n\n---\n\n".join(d.page_content for d in ranked_docs)
        sources = list({d.metadata.get("source", "unknown") for d in ranked_docs})

        prompt = self._build_prompt(question, context_str)
        response = self.llm.invoke(prompt)
        answer = response.content

        return {
            "answer": answer,
            "contexts": [d.page_content for d in ranked_docs],
            "sources": sources,
            "sub_questions": sub_questions,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_prompt(question: str, context: str) -> str:
        return f"""You are a helpful assistant. Answer the question using ONLY the provided context.
If the context does not contain enough information, say so explicitly — do not hallucinate.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
