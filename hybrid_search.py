"""
Hybrid Retriever — dense vector search (Qdrant) + sparse BM25.
Results are fused with Reciprocal Rank Fusion (RRF).
"""

import os
from langchain.schema import Document
from langchain_community.vectorstores import Qdrant
from langchain_openai import OpenAIEmbeddings          # swap for any embedder
from langchain_community.retrievers import BM25Retriever
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


class HybridRetriever:
    """
    Combines:
    • Dense retrieval  — Qdrant vector store with cosine similarity
    • Sparse retrieval — BM25 over the in-memory document corpus
    Scores fused via RRF (Reciprocal Rank Fusion, k=60).
    """

    RRF_K = 60  # RRF constant; higher → more conservative fusion

    def __init__(
        self,
        collection_name: str = "production_rag",
        qdrant_url: str = None,
        embedding_model: str = "text-embedding-3-small",
    ):
        self.collection_name = collection_name
        self._all_docs: list[Document] = []  # kept for BM25 re-indexing

        # Embeddings — using OpenAI small model (fast + cheap); swap freely
        self.embeddings = OpenAIEmbeddings(
            model=embedding_model,
            openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
        )

        # Qdrant client (local by default; point to cloud via QDRANT_URL env var)
        url = qdrant_url or os.environ.get("QDRANT_URL", "http://localhost:6333")
        self.qdrant_client = QdrantClient(url=url)
        self._ensure_collection()

        self.vector_store = Qdrant(
            client=self.qdrant_client,
            collection_name=collection_name,
            embeddings=self.embeddings,
        )
        self.bm25: BM25Retriever | None = None

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def add_documents(self, docs: list[Document]) -> None:
        """Index documents into both Qdrant and the BM25 corpus."""
        self._all_docs.extend(docs)
        self.vector_store.add_documents(docs)
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        if self._all_docs:
            self.bm25 = BM25Retriever.from_documents(self._all_docs)
            self.bm25.k = 20  # retrieve more candidates before RRF

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        """Hybrid retrieval with RRF fusion."""
        # Dense retrieval
        dense_docs = self.vector_store.similarity_search(query, k=top_k * 2)

        # Sparse retrieval (BM25)
        if self.bm25:
            sparse_docs = self.bm25.get_relevant_documents(query)
        else:
            sparse_docs = []

        # Fuse and return top_k
        return self._rrf(dense_docs, sparse_docs, top_k=top_k)

    # ------------------------------------------------------------------
    # RRF fusion
    # ------------------------------------------------------------------

    def _rrf(
        self,
        list_a: list[Document],
        list_b: list[Document],
        top_k: int,
    ) -> list[Document]:
        """
        Reciprocal Rank Fusion.
        score(d) = Σ  1 / (k + rank(d, list_i))
        """
        scores: dict[str, float] = {}
        id_to_doc: dict[str, Document] = {}

        for rank, doc in enumerate(list_a, start=1):
            doc_id = self._doc_id(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.RRF_K + rank)
            id_to_doc[doc_id] = doc

        for rank, doc in enumerate(list_b, start=1):
            doc_id = self._doc_id(doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.RRF_K + rank)
            id_to_doc[doc_id] = doc

        sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
        return [id_to_doc[i] for i in sorted_ids[:top_k]]

    @staticmethod
    def _doc_id(doc: Document) -> str:
        return doc.metadata.get("id", doc.page_content[:80])

    # ------------------------------------------------------------------
    # Qdrant collection bootstrap
    # ------------------------------------------------------------------

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self.qdrant_client.get_collections().collections]
        if self.collection_name not in existing:
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )
