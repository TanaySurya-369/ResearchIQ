"""
ResearchIQ - AI Research & Knowledge Intelligence Platform
Production-Ready Streamlit Application
"""

import hashlib
import logging
from pathlib import Path
import streamlit as st

from src.config import (
    ALLOWED_EXTENSIONS,
    APP_ICON,
    APP_TAGLINE,
    APP_TITLE,
    CHROMA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    DOCUMENTS_DIR,
    EMBEDDING_DIMENSIONS,
    MAX_FILE_SIZE_MB,
)
from src.ingestion.pdf_loader import load_pdf
from src.chunking.text_chunker import chunk_pages
from src.embeddings.gemini_embedder import GeminiEmbedder
from src.vectorstore.chroma_store import ChromaVectorStore
from src.llm.gemini_generator import GeminiGenerator
from src.utils.manifest import ManifestManager
from src.retrieval.query_engine import (
    calculate_grounding_confidence,
    classify_query,
)
from src.retrieval.hybrid_reranker import rerank_candidates
from src.utils.ui import (
    inject_custom_css,
    render_hero,
    render_html,
    render_landing_banner,
    render_markdown_text,
    render_metric_cards,
    render_section_header,
    render_source_badge,
    render_status_bar,
)

# Setup structured logging for RAG pipeline observability
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ResearchIQ")

# ============================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject glassmorphic CSS
inject_custom_css()

# ============================================================
# CACHED SERVICE FACTORIES
# ============================================================

@st.cache_resource(show_spinner=False)
def get_manifest_manager() -> ManifestManager:
    return ManifestManager()


@st.cache_resource(show_spinner=False)
def get_vector_store() -> ChromaVectorStore:
    return ChromaVectorStore(database_path=str(CHROMA_DIR))


@st.cache_resource(show_spinner=False)
def get_embedder() -> GeminiEmbedder:
    return GeminiEmbedder()


@st.cache_resource(show_spinner=False)
def get_generator() -> GeminiGenerator:
    return GeminiGenerator()


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

def init_session_state():
    defaults = {
        "active_doc_hash": None,  # P0 REQUIREMENT: Fresh launch MUST start EMPTY
        "active_doc_name": None,
        "page_count": 0,
        "chunk_count": 0,
        "embedding_dimensions": 0,
        "user_question_input": "",
        "last_question": "",
        "last_answer": None,
        "last_chunks": [],
        "grounding_info": None,
        "chat_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()

manifest_mgr = get_manifest_manager()
vector_store = get_vector_store()

# Verify Gemini API key connection safely
gemini_connected = True
try:
    embedder = get_embedder()
    generator = get_generator()
except Exception as init_err:
    logger.warning("Gemini services unavailable: %s", init_err)
    gemini_connected = False
    embedder = None
    generator = None

# ============================================================
# HERO & TOP STATUS BAR
# ============================================================

render_hero(title=APP_TITLE, subtitle=APP_TAGLINE, icon=APP_ICON)

render_status_bar(
    gemini_connected=gemini_connected,
    active_doc_name=st.session_state.active_doc_name,
    chunk_count=st.session_state.chunk_count,
)

st.divider()

# ============================================================
# SIDEBAR WORKSPACE & RESEARCH LIBRARY
# ============================================================

indexed_docs = manifest_mgr.list_documents()

with st.sidebar:
    render_html("""
    <div style="font-size: 1.2rem; font-weight: 800; color: #f8fafc; margin-bottom: 4px;">
        📄 Research Workspace
    </div>
    <div style="color: #94a3b8; font-size: 0.8rem; margin-bottom: 16px;">
        Upload & manage research papers
    </div>
    """)

    sidebar_file = st.file_uploader(
        "Upload PDF Research Paper",
        type=["pdf"],
        key="sidebar_uploader",
        help="Upload a research paper to index into ChromaDB.",
    )

    st.divider()

    # Research Library Drawer
    render_html("""
    <div style="color: #f8fafc; font-weight: 700; font-size: 0.9rem; margin-bottom: 8px;">
        📚 Research Library
    </div>
    """)

    if not indexed_docs:
        render_html("""
        <div style="color: #64748b; font-size: 0.8rem; font-style: italic; margin-bottom: 12px;">
            No papers indexed yet. Upload a PDF to start.
        </div>
        """)
    else:
        for doc in indexed_docs:
            d_hash = doc["document_hash"]
            d_name = doc["document_name"]
            is_active = (st.session_state.active_doc_hash == d_hash)

            border_style = "border: 1px solid rgba(59, 130, 246, 0.5); background: rgba(59, 130, 246, 0.1);" if is_active else "border: 1px solid rgba(148, 163, 184, 0.12); background: rgba(15, 23, 42, 0.6);"
            active_badge = " <span style='color:#60a5fa; font-weight:bold;'>(Active)</span>" if is_active else ""

            render_html(f"""
            <div style="padding: 10px; border-radius: 12px; {border_style} margin-bottom: 8px;">
                <div style="font-weight: 600; color: #f8fafc; font-size: 0.84rem; word-break: break-word;">
                    📘 {d_name}{active_badge}
                </div>
                <div style="color: #94a3b8; font-size: 0.75rem; margin-top: 2px;">
                    {doc.get('page_count', 0)} Pages • {doc.get('chunk_count', 0)} Chunks
                </div>
            </div>
            """)

            col_select, col_del = st.columns([3, 1])
            with col_select:
                if not is_active:
                    if st.button("Open Paper", key=f"select_{d_hash}", use_container_width=True):
                        logger.info("[ResearchIQ] User selected active paper from library: %s", d_name)
                        st.session_state.active_doc_hash = d_hash
                        st.session_state.active_doc_name = d_name
                        st.session_state.page_count = doc.get("page_count", 0)
                        st.session_state.chunk_count = doc.get("chunk_count", 0)
                        st.session_state.embedding_dimensions = doc.get("embedding_dimensions", 768)
                        st.session_state.last_answer = None
                        st.session_state.last_chunks = []
                        st.session_state.chat_history = []
                        st.rerun()
            with col_del:
                if st.button("🗑️", key=f"del_{d_hash}", help="Delete paper from index"):
                    logger.info("[ResearchIQ] Deleting document record & vectors: %s", d_name)
                    vector_store.delete_document(document_id=d_hash[:12])
                    manifest_mgr.delete_document_record(d_hash)
                    if st.session_state.active_doc_hash == d_hash:
                        st.session_state.active_doc_hash = None
                        st.session_state.active_doc_name = None
                        st.session_state.page_count = 0
                        st.session_state.chunk_count = 0
                        st.session_state.last_answer = None
                    st.rerun()

    st.divider()

    # RAG Pipeline Steps
    render_html("""
    <div style="color: #f8fafc; font-weight: 700; font-size: 0.9rem; margin-bottom: 8px;">
        🔄 RAG Pipeline
    </div>
    """)
    for step in [
        "PDF Ingestion",
        "Semantic Chunking",
        "Gemini Embeddings",
        "ChromaDB Storage",
        "Hybrid Retrieval",
        "Lexical Reranking",
        "Grounded Generation",
        "Source Attribution",
    ]:
        render_html(f"""
        <div class="rq-pipeline-step">
            <div class="rq-pipeline-check">✓</div>
            <div>{step}</div>
        </div>
        """)

# ============================================================
# MAIN APPLICATION WORKSPACE — STATE MACHINE
# ============================================================

active_upload = sidebar_file

# STATE 1: EMPTY (No active document and no file uploaded)
if not st.session_state.active_doc_hash and active_upload is None:
    render_landing_banner()

    render_section_header(
        title="Upload Research Paper",
        subtitle="Select a PDF paper to extract, index, and interrogate.",
        icon="📄",
    )

    main_upload = st.file_uploader(
        "Upload PDF Research Paper",
        type=["pdf"],
        key="main_uploader",
        help="Upload a research paper in PDF format (max 50MB).",
        label_visibility="collapsed",
    )

    if main_upload is not None:
        active_upload = main_upload

# STATE 2: UPLOADED FILE PROCESSING / DUPLICATE RECOGNITION
if active_upload is not None:
    file_bytes = active_upload.getvalue()

    if len(file_bytes) == 0:
        st.error("The uploaded PDF is empty (0 bytes). Please select a valid research paper.")
        st.stop()

    file_size_mb = len(file_bytes) / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        st.error(f"File size ({file_size_mb:.1f} MB) exceeds maximum limit of {MAX_FILE_SIZE_MB} MB.")
        st.stop()

    original_name = Path(active_upload.name).name
    if Path(original_name).suffix.lower() not in ALLOWED_EXTENSIONS:
        st.error("Only PDF files (.pdf) are supported.")
        st.stop()

    doc_hash = hashlib.sha256(file_bytes).hexdigest()
    safe_stem = "".join(c if c.isalnum() else "_" for c in Path(original_name).stem).strip("_")
    saved_path = DOCUMENTS_DIR / f"{safe_stem}_{doc_hash[:10]}.pdf"

    if not saved_path.exists():
        with open(saved_path, "wb") as f:
            f.write(file_bytes)

    existing_record = manifest_mgr.get_document_record(doc_hash, original_name)

    # SHA-256 Duplicate Recognition
    if existing_record and vector_store.document_exists(document_id=doc_hash[:12]):
        render_html(f"""
        <div class="rq-card" style="border-color: rgba(34, 197, 94, 0.3); background: rgba(34, 197, 94, 0.05);">
            <div class="rq-card-title" style="color: #86efac;">
                📘 Paper Recognized: {original_name}
            </div>
            <div class="rq-card-subtitle">
                This paper is already indexed in your ChromaDB vector store ({existing_record.get('page_count', 0)} pages, {existing_record.get('chunk_count', 0)} chunks).
                No re-embedding required!
            </div>
        </div>
        """)

        if st.button("🚀 Load Knowledge Base", type="primary", use_container_width=True):
            logger.info("[ResearchIQ] Reusing existing indexed document: %s (%s)", original_name, doc_hash)
            st.session_state.active_doc_hash = doc_hash
            st.session_state.active_doc_name = original_name
            st.session_state.page_count = existing_record.get("page_count", 0)
            st.session_state.chunk_count = existing_record.get("chunk_count", 0)
            st.session_state.embedding_dimensions = existing_record.get("embedding_dimensions", 768)
            st.session_state.last_answer = None
            st.session_state.last_chunks = []
            st.session_state.chat_history = []
            st.rerun()

    else:
        # New Document Processing UI
        render_html(f"""
        <div class="rq-card">
            <div class="rq-card-title">
                📘 New Research Paper: {original_name} ({file_size_mb:.2f} MB)
            </div>
            <div class="rq-card-subtitle">
                Ready to ingest, chunk, embed, and index into ChromaDB.
            </div>
        </div>
        """)

        if st.button("🚀 Process & Index Research Paper", type="primary", use_container_width=True):
            if not gemini_connected:
                st.error("Cannot process PDF: GEMINI_API_KEY is missing from environment.")
                st.stop()

            try:
                logger.info("[ResearchIQ] Starting PDF indexing pipeline for %s", original_name)
                with st.status("🔬 Building ResearchIQ knowledge base...", expanded=True) as status:
                    st.write("📖 Extracting PDF pages...")
                    pages = load_pdf(str(saved_path))
                    page_count = len(pages)
                    logger.info("[ResearchIQ] Extracted %d pages", page_count)
                    st.write(f"✓ Extracted {page_count} pages.")

                    st.write("✂️ Creating semantic chunks...")
                    chunks = chunk_pages(
                        pages,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                        document_id=doc_hash[:12],
                    )
                    chunk_count = len(chunks)
                    logger.info("[ResearchIQ] Created %d semantic chunks", chunk_count)
                    st.write(f"✓ Created {chunk_count} semantic chunks.")

                    st.write("🧠 Generating Gemini 768-dim embeddings...")
                    texts = [c["text"] for c in chunks]
                    embeddings = embedder.embed_texts(texts)
                    dims = len(embeddings[0]) if embeddings else 768
                    logger.info("[ResearchIQ] Embeddings generated (dims=%d)", dims)
                    st.write(f"✓ Generated {len(embeddings)} vectors.")

                    st.write("🗄️ Indexing vectors in ChromaDB...")
                    vector_store.add_chunks(
                        chunks=chunks,
                        embeddings=embeddings,
                        source=original_name,
                        document_id=doc_hash[:12],
                    )
                    logger.info("[ResearchIQ] ChromaDB upsert completed")
                    st.write("✓ ChromaDB indexing complete.")

                    manifest_mgr.save_document_record(
                        document_hash=doc_hash,
                        original_name=original_name,
                        page_count=page_count,
                        chunk_count=chunk_count,
                        embedding_dimensions=dims,
                    )

                    status.update(label="🎉 Knowledge Base Ready!", state="complete", expanded=False)

                st.session_state.active_doc_hash = doc_hash
                st.session_state.active_doc_name = original_name
                st.session_state.page_count = page_count
                st.session_state.chunk_count = chunk_count
                st.session_state.embedding_dimensions = dims
                st.session_state.last_answer = None
                st.session_state.last_chunks = []
                st.session_state.chat_history = []
                st.rerun()

            except Exception as err:
                logger.exception("[ResearchIQ] Exception during PDF processing")
                st.error(f"❌ Failed to process research paper: {err}")
                with st.expander("Technical details"):
                    st.exception(err)

# STATE 3: ACTIVE DOCUMENT WORKSPACE
if st.session_state.active_doc_hash:
    render_section_header(
        title="Knowledge Base Overview",
        subtitle=f"Active Paper: {st.session_state.active_doc_name}",
        icon="📊",
    )

    render_metric_cards(
        page_count=st.session_state.page_count,
        chunk_count=st.session_state.chunk_count,
        dimensions=st.session_state.embedding_dimensions,
        model_name="Gemini 3.6 Flash",
    )

    st.divider()

    # 14 QUICK ACTION RESEARCH PROMPTS
    render_section_header(
        title="Quick Research Actions",
        subtitle="Click any research shortcut to populate the question box.",
        icon="💡",
    )

    quick_prompts = [
        ("📌 Summary & Objectives", "Summarize the research paper and explain its main objectives."),
        ("🔬 Methodology", "What methodology does the research paper use? Explain the main steps and techniques."),
        ("📊 Key Findings", "What are the key findings and results reported in the research paper?"),
        ("⚠️ Limitations", "What limitations of the proposed approach are identified in the research paper?"),
        ("🚀 Future Work", "What future work or improvements are proposed in the research paper?"),
        ("🎯 Research Problem", "What specific problem does this research paper attempt to solve?"),
        ("💡 Proposed Solution", "What is the proposed solution or system described in the research paper?"),
        ("🧠 Architecture", "Explain the technical architecture and major components of the proposed system."),
        ("📈 Performance", "What evaluation metrics, experiments, and performance results are reported in the research paper?"),
        ("🔍 Dataset", "What datasets or data sources are used in the research paper?"),
        ("⚖️ Comparison", "How does the proposed approach compare with existing or traditional approaches?"),
        ("🧪 Experimental Setup", "Explain the experimental setup, simulation environment, or testing methodology used in the research."),
        ("📝 Abstract Summary", "Explain the entire research paper in simple terms while preserving important technical details."),
        ("👨‍🎓 Interview Prep", "Generate the most important technical questions an interviewer could ask about this research paper and provide answers grounded in the paper."),
    ]

    # Grid of Quick Action Buttons
    cols_per_row = 3
    rows = [quick_prompts[i : i + cols_per_row] for i in range(0, len(quick_prompts), cols_per_row)]
    for r_idx, row in enumerate(rows):
        p_cols = st.columns(len(row))
        for c_idx, (label, p_text) in enumerate(row):
            with p_cols[c_idx]:
                if st.button(label, key=f"qp_{r_idx}_{c_idx}", use_container_width=True):
                    logger.info("[ResearchIQ] Quick prompt clicked: %s", label)
                    st.session_state["user_question_input"] = p_text
                    st.rerun()

    st.divider()

    # QUESTION INPUT & ASK BUTTON
    render_section_header(
        title="Ask ResearchIQ",
        subtitle="Interrogate your active paper using hybrid RAG and reranking.",
        icon="💬",
    )

    question_text = st.text_area(
        "Research Question Input",
        key="user_question_input",
        placeholder="Type a question or select a Quick Research Action above...",
        height=100,
        label_visibility="collapsed",
    )

    ask_button = st.button("🔎 Ask ResearchIQ", type="primary", use_container_width=True)

    if ask_button:
        query_str = st.session_state.get("user_question_input", "").strip()

        if not query_str:
            st.warning("Please enter a research question or select a Quick Research Action above.")
        elif not gemini_connected:
            st.error("Gemini API key is missing. Please set GEMINI_API_KEY in your .env file.")
        else:
            try:
                logger.info("[ResearchIQ] ================= RAG START =================")
                logger.info("[ResearchIQ] Question received: %s", query_str)
                logger.info("[ResearchIQ] Active document hash: %s (%s)", st.session_state.active_doc_name, st.session_state.active_doc_hash[:12])

                # Stage 1: Query Embedding
                with st.spinner("🧠 Analyzing query & generating embedding..."):
                    logger.info("[ResearchIQ] Generating query embedding...")
                    query_vec = embedder.embed_query(query_str)
                    logger.info("[ResearchIQ] Query embedding generated (dim=%d)", len(query_vec))

                if len(query_vec) != EMBEDDING_DIMENSIONS:
                    raise ValueError(f"Query vector dimension mismatch: {len(query_vec)} vs expected {EMBEDDING_DIMENSIONS}")

                # Stage 2: Intent Classification & Hybrid Candidate Pool Retrieval
                query_info = classify_query(query_str)
                final_k = query_info.get("recommended_top_k", DEFAULT_TOP_K)
                candidate_k = max(15, final_k * 3)
                logger.info("[ResearchIQ] Query classified (intent=%s, candidate_k=%d, final_k=%d)", query_info["intent"], candidate_k, final_k)

                with st.spinner(f"🔍 Hybrid retrieval & keyword reranking (Intent: {query_info['intent']})..."):
                    doc_id_filter = st.session_state.active_doc_hash[:12]
                    logger.info("[ResearchIQ] ChromaDB candidate search starting (candidate_k=%d, doc_id=%s)", candidate_k, doc_id_filter)
                    candidates = vector_store.search(
                        query_embedding=query_vec,
                        top_k=candidate_k,
                        document_id=doc_id_filter,
                    )
                    logger.info("[ResearchIQ] Retrieved %d candidates from ChromaDB", len(candidates))

                    # Stage 3: Lexical Keyword Reranking
                    reranked_chunks = rerank_candidates(
                        query=query_str,
                        candidates=candidates,
                        semantic_weight=0.7,
                        lexical_weight=0.3,
                        final_k=final_k,
                    )
                    logger.info("[ResearchIQ] Candidate reranking complete (%d selected evidence chunks)", len(reranked_chunks))

                if not reranked_chunks:
                    logger.warning("[ResearchIQ] Zero relevant chunks retrieved for question")
                    st.warning("🔎 No relevant evidence passages were found in this paper for your query. Try asking a more specific question.")
                    st.session_state.last_answer = None
                    st.session_state.last_chunks = []
                else:
                    # Stage 4: Grounding Analysis & Gemini Generation
                    grounding_score = calculate_grounding_confidence(reranked_chunks)
                    st.session_state.grounding_info = grounding_score
                    logger.info("[ResearchIQ] Grounding confidence: %s (min_dist=%s)", grounding_score["level"], grounding_score["min_distance"])

                    with st.spinner("🤖 Generating grounded answer with Gemini 3.6 Flash..."):
                        logger.info("[ResearchIQ] Gemini generation starting...")
                        ans = generator.generate_answer(
                            question=query_str,
                            retrieved_chunks=reranked_chunks,
                        )
                        logger.info("[ResearchIQ] Answer generated successfully (length=%d)", len(ans))

                    # Update Persistent Session State
                    st.session_state.last_question = query_str
                    st.session_state.last_answer = ans
                    st.session_state.last_chunks = reranked_chunks
                    st.session_state.chat_history.append({
                        "question": query_str,
                        "answer": ans,
                        "grounding": grounding_score,
                    })
                    logger.info("[ResearchIQ] ================= RAG COMPLETE =================")

            except Exception as err:
                logger.exception("[ResearchIQ] RAG Execution Failure")
                st.error(f"❌ ResearchIQ encountered an error: {err}")
                with st.expander("Technical details"):
                    st.exception(err)

    # RENDER GROUNDED ANSWER & EVIDENCE (PERSISTENT OUTSIDE ASK_BUTTON CHECK)
    if st.session_state.last_answer:
        st.divider()

        grounding = st.session_state.grounding_info or {}
        badge_html = f"<span style='color:{grounding.get('color', '#86efac')}; font-weight:bold; font-size:0.88rem; padding:4px 12px; border-radius:999px; background:rgba(255,255,255,0.05); border:1px solid {grounding.get('color', '#86efac')};'>{grounding.get('badge', '🟢 Grounded Answer')}</span>"

        render_html(f"""
        <div style="display: flex; align-items: center; justify-content: space-between; margin-top: 1rem; margin-bottom: 0.8rem;">
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="width: 40px; height: 40px; border-radius: 12px; background: rgba(99, 102, 241, 0.15); border: 1px solid rgba(99, 102, 241, 0.25); display: flex; align-items: center; justify-content: center; font-size: 20px;">
                    🧠
                </div>
                <div>
                    <div class="rq-card-title" style="margin-bottom:0;">ResearchIQ Grounded Answer</div>
                    <div class="rq-card-subtitle">Generated strictly from retrieved paper evidence</div>
                </div>
            </div>
            <div>{badge_html}</div>
        </div>
        """)

        render_markdown_text(st.session_state.last_answer)

        st.divider()

        # Evidence Explorer
        render_section_header(
            title="Retrieved Evidence Passages",
            subtitle="Top reranked evidence passages from ChromaDB",
            icon="📚",
        )

        for idx, chunk in enumerate(st.session_state.last_chunks, start=1):
            page_num = chunk.get("page_number", "Unknown")
            dist = chunk.get("distance")
            h_score = chunk.get("hybrid_score")

            dist_str = f" • Distance: {dist:.4f}" if isinstance(dist, (int, float)) else ""
            hybrid_str = f" • Hybrid Score: {h_score:.4f}" if isinstance(h_score, (int, float)) else ""

            label = f"Evidence #{idx} (Page {page_num}{dist_str}{hybrid_str})"

            with st.expander(label):
                st.markdown(f"**Chunk ID:** `{chunk.get('chunk_id')}`")
                if "semantic_sim" in chunk and "lexical_score" in chunk:
                    st.markdown(f"**Semantic Similarity:** `{chunk['semantic_sim']}` | **Lexical Keyword Score:** `{chunk['lexical_score']}`")
                st.write(chunk.get("text", ""))

        st.divider()

        # Sources Used Badges
        render_section_header(
            title="Source Attributions",
            subtitle="Pages containing the retrieved evidence",
            icon="📌",
        )

        source_pages = sorted({
            c.get("page_number")
            for c in st.session_state.last_chunks
            if isinstance(c.get("page_number"), int)
        })

        if source_pages:
            badge_cols = st.columns(min(len(source_pages), 6))
            for i, pnum in enumerate(source_pages):
                with badge_cols[i % 6]:
                    render_source_badge(st.session_state.active_doc_name, pnum)

    # Conversational Q&A History
    if len(st.session_state.chat_history) > 1:
        st.divider()
        render_section_header(
            title="Research Q&A History",
            subtitle="Previous questions asked in this session",
            icon="📜",
        )

        for idx, item in enumerate(reversed(st.session_state.chat_history[1:]), start=1):
            with st.expander(f"Q: {item['question']}"):
                render_markdown_text(item["answer"])