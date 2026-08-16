# ResearchIQ

ResearchIQ is a local Python application for exploring collections of research PDFs with a retrieval-augmented generation (RAG) workflow. It ingests PDF documents, splits them into coherent text chunks, embeds the chunks with Gemini embeddings, stores them in a local ChromaDB collection, retrieves relevant passages for a user query, reranks candidates, and then generates a grounded answer with page-level evidence.

## Problem statement

Researchers often need to quickly find information inside a set of PDF papers without manually reading each document. This app is designed to provide a focused, local-first workflow for searching and understanding a research library while keeping evidence tied to source pages.

## Architecture

The app uses a straightforward, local RAG pipeline:

- PDF ingestion with pypdf
- text chunking with metadata and stable chunk identifiers
- Gemini text embedding generation
- ChromaDB persistence for local semantic retrieval
- semantic search plus hybrid reranking with lexical scoring
- grounded answer generation using Gemini
- page-level source attribution in the UI
- multi-document isolation and duplicate detection

## PDF ingestion

The application reads uploaded PDF files from the local workspace and extracts page text. It keeps page numbers and document metadata so retrieved evidence can be mapped back to the originating source material.

## Semantic chunking

Text is split into overlapping chunks so each chunk preserves enough context for retrieval while remaining manageable for embedding and generation. Chunk metadata includes the page number and the source document.

## Gemini embeddings

The application uses the Google Gemini embedding model configured in the project settings. Embeddings are stored alongside chunk metadata in the vector database for semantic similarity search.

## ChromaDB

ChromaDB stores document chunks persistently on disk in the local project data directory. Each chunk is associated with a document identifier so searches can be scoped to the active or selected paper and multi-document libraries remain isolated.

## Semantic retrieval

A user query is converted into an embedding and compared against document chunks in ChromaDB. This produces semantically similar candidate passages related to the question.

## Hybrid retrieval and lexical reranking

The system combines semantic similarity with lexical signal to boost chunks that include important terms from the query. This helps prioritize highly relevant evidence when the query contains domain-specific terminology.

## Grounding

Retrieved chunks are used as evidence for generation. The answer path is designed to keep responses grounded in the document content rather than free-form model knowledge.

## Gemini generation

The generation layer sends the relevant context and the user question to the Gemini model so it can synthesize a concise response grounded in the retrieved passages.

## Page-level source attribution

The UI shows evidence snippets and page references so users can inspect where the answer came from. This keeps the workflow transparent and helps researchers validate the model output against the underlying paper.

## Multi-document support

The project supports a library of research PDFs and keeps documents isolated by document identity. Users can select an active document and ask questions against the local knowledge base built from that paper or document set.

## Duplicate detection

Uploaded PDFs are checked using a content hash so duplicate files are detected and reprocessing is avoided when the same document is added again.

## Installation

```bash
cd ResearchIQ
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Then install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Environment configuration

Create a `.env` file in the project root with your Gemini API key and model settings.

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_GENERATION_MODEL=gemini-3.6-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

A safe template is provided in `.env.example`.

## Local execution

Start the app:

```bash
streamlit run app.py
```

The application opens in the browser and allows uploading PDFs, indexing them, selecting an active document, and asking research questions from the local RAG flow.

## Testing

Run the project tests:

```bash
pytest tests/ -v
```

## Limitations

- The app is local-first and designed for a personal or research workflow rather than a public cloud deployment.
- Retrieval quality depends on the quality of the PDF text and the selected embedding model.
- Answers are grounded in retrieved passages but should still be reviewed by the user for correctness, especially in technical or ambiguous cases.
- This project does not claim OCR support unless it is explicitly added and validated.
- The app is not a guarantee of perfect factual accuracy for every research question.

## Repository structure

```text
ResearchIQ/
├── app.py
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── src/
│   ├── config.py
│   ├── chunking/
│   ├── embeddings/
│   ├── ingestion/
│   ├── llm/
│   ├── retrieval/
│   ├── utils/
│   └── vectorstore/
├── tests/
├── data/
│   ├── chroma/
│   ├── documents/
│   └── manifests/
└── .venv/
```

The runtime directories under `data/` are local working data and should be ignored in a public GitHub repository.

