"""
Unit tests for ManifestManager in src/utils/manifest.py
"""

from src.utils.manifest import ManifestManager


def test_manifest_save_and_get(temp_dir):
    """Verify saving document records and listing documents in manifest."""
    manifest_file = temp_dir / "document_manifest.json"
    mgr = ManifestManager(manifest_path=manifest_file)

    doc_hash = "abc123def456"
    mgr.save_document_record(
        document_hash=doc_hash,
        original_name="deep_learning.pdf",
        page_count=12,
        chunk_count=45,
        embedding_dimensions=768,
    )

    rec = mgr.get_document_record(doc_hash)
    assert rec is not None
    assert rec["document_name"] == "deep_learning.pdf"
    assert rec["page_count"] == 12
    assert rec["chunk_count"] == 45

    docs = mgr.list_documents()
    assert len(docs) == 1
    assert docs[0]["document_hash"] == doc_hash

    # Delete record
    assert mgr.delete_document_record(doc_hash) is True
    assert len(mgr.list_documents()) == 0
