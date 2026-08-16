"""
ResearchIQ - ChromaDB Vector Store Service

Persistent vector storage and semantic retrieval for research documents.
Ensures document-level isolation, prevents chunk ID collisions, and supports multi-paper indexing.
"""

from pathlib import Path
from typing import Dict, List, Optional
import chromadb
from src.config import CHROMA_DIR, DEFAULT_COLLECTION_NAME


class ChromaVectorStore:
    """Persistent ChromaDB client for indexing and retrieving document embeddings."""

    def __init__(
        self,
        database_path: str = str(CHROMA_DIR),
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ):
        if not database_path:
            raise ValueError("database_path cannot be empty.")
        if not collection_name:
            raise ValueError("collection_name cannot be empty.")

        self.database_path = Path(database_path)
        self.database_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        try:
            self.client = chromadb.PersistentClient(path=str(self.database_path))
            self.collection = self.client.get_or_create_collection(name=self.collection_name)
        except Exception as error:
            raise RuntimeError(
                f"Failed to initialize ChromaDB PersistentClient at {self.database_path}: {error}"
            ) from error

    def _create_document_id(self, source: str) -> str:
        """Generate safe document identifier stem."""
        filename = Path(source).stem
        cleaned = "".join(c if c.isalnum() else "_" for c in filename).strip("_").lower()
        return cleaned or "document"

    def add_chunks(
        self,
        chunks: List[Dict],
        embeddings: List[List[float]],
        source: str = "unknown.pdf",
        document_id: Optional[str] = None,
    ) -> None:
        """
        Store document chunks, embeddings, and metadata in ChromaDB.
        Prefixes chunk IDs with document_id to guarantee unique vector keys across documents.
        """
        if not chunks:
            raise ValueError("Cannot add empty chunk list.")
        if not embeddings:
            raise ValueError("Cannot add empty embedding list.")
        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings.")

        source_name = Path(source).name if source else "unknown.pdf"
        doc_id = str(document_id).strip() if document_id else self._create_document_id(source_name)

        ids = []
        documents = []
        metadatas = []
        valid_embeddings = []

        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings), start=1):
            if not isinstance(chunk, dict):
                raise ValueError(f"Chunk at index {idx} is not a dictionary.")

            text = str(chunk.get("text", "")).strip()
            if not text:
                continue

            page_number = int(chunk.get("page_number", 0))
            raw_chunk_id = str(chunk.get("chunk_id", f"c_{idx}"))

            unique_id = f"{doc_id}__{raw_chunk_id}"

            ids.append(unique_id)
            documents.append(text)
            metadatas.append({
                "document_id": doc_id,
                "source": source_name,
                "page_number": page_number,
                "original_chunk_id": raw_chunk_id,
            })
            valid_embeddings.append([float(val) for val in embedding])

        if not ids:
            return

        try:
            self.collection.upsert(
                ids=ids,
                embeddings=valid_embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as error:
            raise RuntimeError(
                f"Failed to upsert chunks for document '{source_name}' (ID: {doc_id}): {error}"
            ) from error

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        document_id: Optional[str] = None,
        source: Optional[str] = None,
    ) -> List[Dict]:
        """
        Perform semantic similarity search against indexed document chunks.
        Strictly filters by document_id or source when provided.
        """
        if not query_embedding:
            raise ValueError("Query embedding vector cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        total_count = self.collection.count()
        if total_count == 0:
            return []

        n_results = min(top_k, total_count)

        where = None
        if document_id and source:
            where = {"$and": [{"document_id": str(document_id)}, {"source": Path(source).name}]}
        elif document_id:
            where = {"document_id": str(document_id)}
        elif source:
            where = {"source": Path(source).name}

        try:
            kwargs = {"query_embeddings": [query_embedding], "n_results": n_results}
            if where:
                kwargs["where"] = where

            results = self.collection.query(**kwargs)
        except Exception as error:
            raise RuntimeError(f"ChromaDB search failed: {error}") from error

        docs = results.get("documents", [[]])[0] or []
        metas = results.get("metadatas", [[]])[0] or []
        ids = results.get("ids", [[]])[0] or []
        dists = results.get("distances", [[]])[0] or []

        retrieved = []
        for i, text in enumerate(docs):
            meta = metas[i] if i < len(metas) else {}
            chunk_id = ids[i] if i < len(ids) else ""
            dist = dists[i] if i < len(dists) else None

            retrieved.append({
                "chunk_id": chunk_id,
                "text": text or "",
                "page_number": meta.get("page_number", 0),
                "source": meta.get("source", "unknown.pdf"),
                "document_id": meta.get("document_id", ""),
                "original_chunk_id": meta.get("original_chunk_id", ""),
                "distance": dist,
            })

        return retrieved

    def count(self, document_id: Optional[str] = None, source: Optional[str] = None) -> int:
        """Count stored vector records, optionally filtered by document."""
        if not document_id and not source:
            return self.collection.count()

        where = None
        if document_id and source:
            where = {"$and": [{"document_id": str(document_id)}, {"source": Path(source).name}]}
        elif document_id:
            where = {"document_id": str(document_id)}
        elif source:
            where = {"source": Path(source).name}

        try:
            res = self.collection.get(where=where, include=[])
            return len(res.get("ids", []))
        except Exception as error:
            raise RuntimeError(f"Failed to count ChromaDB records: {error}") from error

    def delete_document(self, document_id: Optional[str] = None, source: Optional[str] = None) -> None:
        """Delete all vectors associated with a document."""
        if not document_id and not source:
            raise ValueError("Must provide document_id or source to delete.")

        where = None
        if document_id and source:
            where = {"$and": [{"document_id": str(document_id)}, {"source": Path(source).name}]}
        elif document_id:
            where = {"document_id": str(document_id)}
        else:
            where = {"source": Path(source).name}

        try:
            self.collection.delete(where=where)
        except Exception as error:
            raise RuntimeError(f"Failed to delete document from ChromaDB: {error}") from error

    def document_exists(self, document_id: Optional[str] = None, source: Optional[str] = None) -> bool:
        """Check if vectors exist for document."""
        return self.count(document_id=document_id, source=source) > 0

    def list_documents(self) -> List[Dict]:
        """List distinct document records indexed in ChromaDB."""
        try:
            records = self.collection.get(include=["metadatas"])
            metas = records.get("metadatas", []) or []

            docs_map = {}
            for meta in metas:
                if not meta or not isinstance(meta, dict):
                    continue
                doc_id = meta.get("document_id")
                source = meta.get("source", "unknown.pdf")
                if doc_id and doc_id not in docs_map:
                    docs_map[doc_id] = {
                        "document_id": doc_id,
                        "source": source,
                    }
            return list(docs_map.values())
        except Exception:
            return []