"""
ResearchIQ - Central Configuration Module
"""

import os
from pathlib import Path

# ============================================================
# PATH CONFIGURATION
# ============================================================

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CHROMA_DIR = DATA_DIR / "chroma"
MANIFESTS_DIR = DATA_DIR / "manifests"
PROCESSED_DIR = MANIFESTS_DIR  # Alias for backward compatibility
MANIFEST_PATH = MANIFESTS_DIR / "document_manifest.json"

# Ensure required data directories exist at runtime
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# AI MODEL CONFIGURATION
# ============================================================

# Gemini embedding settings
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001",
)
EMBEDDING_DIMENSIONS = 768

# Gemini text generation settings
DEFAULT_GENERATION_MODEL = os.getenv(
    "GEMINI_GENERATION_MODEL",
    "gemini-3.6-flash",
)

# ============================================================
# RAG PIPELINE CONFIGURATION
# ============================================================

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_TOP_K = 5
DEFAULT_COLLECTION_NAME = "researchiq_documents"

# ============================================================
# APPLICATION METADATA & SECURITY
# ============================================================

APP_TITLE = "ResearchIQ"
APP_ICON = "🔬"
APP_TAGLINE = "AI Research & Knowledge Intelligence Platform"

MAX_FILE_SIZE_MB = 50.0
ALLOWED_EXTENSIONS = {".pdf"}
