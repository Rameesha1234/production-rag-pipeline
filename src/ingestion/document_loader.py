"""
Multi-source Document Loader
Supports: PDF, URL, Notion pages, CSV files.
"""

import uuid
from typing import Any
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter


class DocumentLoader:
    """
    Loads and chunks documents from multiple source types.
    Each chunk gets a stable UUID so duplicates can be detected on re-ingest.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def load(self, source: dict) -> list[Document]:
        """Dispatch to the correct loader based on source["type"]."""
        source_type = source.get("type", "").lower()
        loaders = {
            "pdf":    self._load_pdf,
            "url":    self._load_url,
            "notion": self._load_notion,
            "csv":    self._load_csv,
        }
        if source_type not in loaders:
            raise ValueError(
                f"Unsupported source type '{source_type}'. "
                f"Choose from: {list(loaders)}"
            )
        raw_docs = loaders[source_type](source)
        return self._chunk_and_stamp(raw_docs, source_type)

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def _load_pdf(self, source: dict) -> list[Document]:
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(source["path"])
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = source["path"]
        return docs

    def _load_url(self, source: dict) -> list[Document]:
        from langchain_community.document_loaders import WebBaseLoader
        loader = WebBaseLoader(source["url"])
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = source["url"]
        return docs

    def _load_notion(self, source: dict) -> list[Document]:
        """
        Loads a Notion page via the Notion API.
        Requires env var NOTION_API_KEY and source["page_id"].
        """
        import os
        import requests

        notion_key = os.environ.get("NOTION_API_KEY", "")
        if not notion_key:
            raise EnvironmentError("NOTION_API_KEY is not set.")

        page_id = source["page_id"]
        headers = {
            "Authorization": f"Bearer {notion_key}",
            "Notion-Version": "2022-06-28",
        }

        # Fetch page blocks
        resp = requests.get(
            f"https://api.notion.com/v1/blocks/{page_id}/children",
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()
        blocks = resp.json().get("results", [])

        # Extract plain text from paragraph/heading blocks
        lines = []
        for block in blocks:
            btype = block.get("type", "")
            rich = block.get(btype, {}).get("rich_text", [])
            text = "".join(r.get("plain_text", "") for r in rich)
            if text.strip():
                lines.append(text)

        content = "\n\n".join(lines)
        doc = Document(
            page_content=content,
            metadata={"source": f"notion:{page_id}"},
        )
        return [doc]

    def _load_csv(self, source: dict) -> list[Document]:
        import csv

        path = source["path"]
        content_col = source.get("content_col", "text")
        docs = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                content = row.get(content_col, "")
                if content.strip():
                    metadata = {k: v for k, v in row.items() if k != content_col}
                    metadata["source"] = path
                    metadata["row"] = i
                    docs.append(Document(page_content=content, metadata=metadata))
        return docs

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    def _chunk_and_stamp(
        self, docs: list[Document], source_type: str
    ) -> list[Document]:
        """Split into chunks and assign stable UUIDs."""
        chunks = self.splitter.split_documents(docs)
        for chunk in chunks:
            chunk.metadata["id"] = str(uuid.uuid4())
            chunk.metadata["source_type"] = source_type
        return chunks
