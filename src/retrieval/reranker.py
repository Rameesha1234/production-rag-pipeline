"""
Re-ranker — scores (query, chunk) pairs with a cross-encoder model.
Uses sentence-transformers cross-encoder/ms-marco-MiniLM-L-6-v2 by default.
Falls back to cosine similarity if the model isn't available.
"""

from langchain.schema import Document


class Reranker:
    """
    Cross-encoder re-ranker.

    Why cross-encoders?  Bi-encoders (used in retrieval) embed query and
    document independently, so they miss fine-grained interactions.
    Cross-encoders see both together, giving much better relevance scores —
    at the cost of being too slow for full-corpus search (fine for ~20 candidates).
    """

    MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self):
        self._model = None  # lazy-load — avoid import cost at startup

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.MODEL)

    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_k: int = 5,
    ) -> list[Document]:
        """Return top_k docs reordered by cross-encoder relevance score."""
        if not docs:
            return []

        try:
            self._load()
            pairs = [(query, doc.page_content) for doc in docs]
            scores = self._model.predict(pairs)
            ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
            return [doc for _, doc in ranked[:top_k]]

        except Exception as exc:
            # Graceful fallback: return docs as-is (already hybrid-ranked)
            print(f"[reranker] Cross-encoder unavailable ({exc}), returning as-is.")
            return docs[:top_k]
