# TAXAI INTELLIGENCE

## AI-Powered Indian Income Tax Document Intelligence

TAXAI INTELLIGENCE is an AI-powered application designed to analyze Indian Income Tax documents and answer user queries using Retrieval-Augmented Generation (RAG).

The application retrieves relevant information from a curated tax knowledge base and uses a Large Language Model (LLM) to generate contextual, grounded responses with source references.

## Problem Statement

General-purpose AI models may provide inaccurate, outdated, or hallucinated answers to tax-related questions.

TAXAI INTELLIGENCE aims to improve answer reliability by grounding AI responses in relevant Income Tax documents, enabling users to retrieve supporting information and verify the source material.

## Objectives

- Build an AI-powered Indian Income Tax knowledge assistant.
- Ingest and process Income Tax PDF documents.
- Extract, clean, and segment document text into meaningful chunks.
- Generate embeddings for semantic search.
- Store document embeddings in a vector database.
- Retrieve relevant content based on user queries.
- Generate contextual answers using an LLM.
- Provide source references for retrieved information.
- Reduce unsupported AI responses through grounding and validation.

## MVP 1 Scope

The first version will implement:

- PDF document upload
- Text extraction
- Document chunking
- Metadata management
- Text embeddings
- Vector database storage
- Semantic search
- Context retrieval
- LLM-powered response generation
- Source references
- Conversation history
- Basic evaluation and testing

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM | DeepSeek API |
| Embedding Model | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Document Format | PDF |
| Development Environment | VS Code |

## High-Level Architecture

User Query  
↓  
Streamlit Interface  
↓  
Query Processing  
↓  
Embedding Generation  
↓  
Semantic Retrieval  
↓  
ChromaDB  
↓  
Context Construction  
↓  
DeepSeek LLM  
↓  
Grounded Response with Sources

## Document Processing Pipeline

PDF Upload  
↓  
Text Extraction  
↓  
Text Cleaning  
↓  
Chunking  
↓  
Metadata Assignment  
↓  
Embedding Generation  
↓  
Vector Database Storage

## Query Processing Pipeline

User Question  
↓  
Query Embedding  
↓  
Semantic Search  
↓  
Relevant Chunk Retrieval  
↓  
Context Assembly  
↓  
LLM Response Generation  
↓  
Source References

## Key Design Principles

- Modular architecture
- Separation of retrieval and generation
- Knowledge base independent of application logic
- Reusable AI components
- Grounded responses
- Source transparency
- Maintainability
- Testability

## Disclaimer

TAXAI INTELLIGENCE is an AI-assisted document intelligence and research tool. Its outputs are intended for informational and research purposes and should not be treated as a substitute for professional tax advice.

## Project Status

**MVP 1 — Implemented & Runnable**

A working, modular RAG application with a Streamlit UI, DeepSeek-backed
grounded answering, ChromaDB vector storage, and a passing test suite.

---

## Quickstart

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies

pip install -r requirements.txt

# 3. Configure secrets
cp env.sample .env          # then edit .env and set DEEPSEEK_API_KEY

# 4. (optional) generate a sample tax PDF for testing
python -m scripts.make_sample_pdf     # writes data/sample_income_tax.pdf

# 5. Run the app
streamlit run app.py
```

Open http://localhost:8501, upload Income Tax PDFs in the sidebar, then ask
questions in the chat.

### Run the tests

```bash
pytest                # runs the full suite under tests/
```

### Ingest documents from the CLI

```bash
python -m scripts.ingest_cli data/sample_income_tax.pdf
python -m scripts.ingest_cli --clear path/to/more/*.pdf
```

---

## Project Structure

```
taxai-intelligence/
├── app.py                      # Streamlit UI (presentation layer)
├── config/
│   └── settings.py             # central, env-driven configuration
├── core/                       # AI processing + orchestration
│   ├── pdf_loader.py           # PDF -> per-page text (pypdf)
│   ├── text_utils.py           # cleaning, section detection, chunking
│   ├── embeddings.py           # Sentence-Transformers wrapper (+ fallback)
│   ├── vector_store.py         # ChromaDB wrapper
│   ├── retriever.py            # semantic + section-aware retrieval
│   ├── context_builder.py      # citation-labelled prompt context
│   ├── llm_client.py           # DeepSeek client (OpenAI-compatible)
│   ├── response_validator.py   # grounding / citation checks
│   └── rag_pipeline.py         # end-to-end orchestration
├── scripts/
│   ├── ingest_cli.py           # CLI ingestion
│   └── make_sample_pdf.py      # dependency-free sample PDF generator
├── tests/                      # pytest suite (unit + e2e, LLM mocked)
├── utils/logger.py             # structured logging
└── requirements.txt
```

## How It Works

**Ingestion:** PDF -> per-page text (`pypdf`) -> clean -> overlapping chunk ->
detect tax sections (e.g. `80C`) -> embed (`all-MiniLM-L6-v2`) -> upsert into
ChromaDB with `source` / `page` / `section` metadata.

**Query:** embed question -> semantic search (with optional section-aware
metadata filter) -> relevance floor -> build `[S1]...`-cited context ->
DeepSeek answer -> grounding validation -> response + sources.

**Graceful degradation:**

- No `DEEPSEEK_API_KEY` -> returns grounded, cited excerpts (extractive mode).
- `sentence-transformers` unavailable -> deterministic hashing-embedding fallback.
- No indexed documents -> clear prompt to upload sources.

## Configuration

All tunables live in `config/settings.py` and are overridable via `.env`
(see `env.sample`): embedding model, vector path, chunk size/overlap,
`TOP_K`, context budget, relevance floor, DeepSeek model and parameters.

## Reliability & Grounding

- Retrieval relevance threshold to avoid low-signal context.
- Citation tags validated against provided sources.
- Lexical-overlap heuristic flags potential unsupported content.
- Explicit "not found in documents" behaviour instead of guessing.
- Mandatory disclaimer surfaced in the UI and every answer.
