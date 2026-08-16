"""
ResearchIQ - Document Manifest Manager

Manages indexing metadata for uploaded research papers in `document_manifest.json`.
Supports multi-document registry and maintains backward compatibility with legacy single-doc schemas.
"""

import json
import time
from typing import Dict, List, Optional
from src.config import MANIFEST_PATH, PROCESSED_DIR


class ManifestManager:
    """Thread-safe document manifest storage and helper class."""

    def __init__(self, manifest_path=MANIFEST_PATH):
        self.manifest_path = manifest_path
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    def load_manifest(self) -> Dict:
        """Load document manifest from file."""
        if not self.manifest_path.exists():
            return {"documents": {}, "last_processed": None}

        try:
            with open(self.manifest_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, dict):
                return {"documents": {}, "last_processed": None}

            # Normalize legacy flat structure into hash-indexed document dict
            if "documents" not in data or not isinstance(data.get("documents"), dict):
                documents = {}
                if "document_hash" in data:
                    doc_hash = data["document_hash"]
                    documents[doc_hash] = {
                        "document_hash": doc_hash,
                        "document_name": data.get("document_name", "unknown.pdf"),
                        "processed": data.get("processed", True),
                        "page_count": data.get("page_count", 0),
                        "chunk_count": data.get("chunk_count", 0),
                        "embedding_dimensions": data.get("embedding_dimensions", 0),
                        "processed_at": data.get("processed_at", ""),
                    }
                data = {
                    "documents": documents,
                    "last_processed": data.get("document_hash"),
                }

            return data

        except (json.JSONDecodeError, OSError):
            return {"documents": {}, "last_processed": None}

    def save_manifest(self, data: Dict) -> None:
        """Save manifest data to disk."""
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

    def get_document_record(
        self,
        document_hash: str,
        original_name: Optional[str] = None,
    ) -> Optional[Dict]:
        """Fetch document metadata record by hash."""
        if not document_hash:
            return None

        manifest = self.load_manifest()
        documents = manifest.get("documents", {})

        if document_hash in documents:
            return documents[document_hash]

        if original_name:
            for record in documents.values():
                if record.get("document_name") == original_name:
                    return record

        return None

    def save_document_record(
        self,
        document_hash: str,
        original_name: str,
        page_count: int,
        chunk_count: int,
        embedding_dimensions: int,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """Save or update a document record in manifest."""
        manifest = self.load_manifest()
        documents = manifest.get("documents", {})

        record = {
            "document_hash": document_hash,
            "document_name": original_name,
            "processed": True,
            "page_count": page_count,
            "chunk_count": chunk_count,
            "embedding_dimensions": embedding_dimensions,
            "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if metadata:
            record.update(metadata)

        documents[document_hash] = record
        manifest["documents"] = documents
        manifest["last_processed"] = document_hash

        self.save_manifest(manifest)
        return record

    def list_documents(self) -> List[Dict]:
        """Return list of all indexed document records."""
        manifest = self.load_manifest()
        documents = manifest.get("documents", {})
        return list(documents.values())

    def delete_document_record(self, document_hash: str) -> bool:
        """Delete document record from manifest."""
        manifest = self.load_manifest()
        documents = manifest.get("documents", {})

        if document_hash in documents:
            del documents[document_hash]
            if manifest.get("last_processed") == document_hash:
                manifest["last_processed"] = next(iter(documents.keys()), None)
            manifest["documents"] = documents
            self.save_manifest(manifest)
            return True

        return False
