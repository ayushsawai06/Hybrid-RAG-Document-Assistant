# Hybrid RAG Document Assistant

A modular document Q&A and summarization CLI using LangChain, dense vector search, BM25 lexical search, reciprocal-rank fusion, and source citations.

## Features

- Ingests PDF, Markdown, and plain-text files from a directory.
- Splits documents into overlapping chunks and stores dense embeddings in a local Chroma database.
- Combines semantic retrieval with BM25 keyword retrieval using reciprocal-rank fusion.
- Answers questions and creates focused summaries from retrieved context, with source citations.
- Keeps configuration, ingestion, retrieval, generation, and CLI code in separate modules.

## Architecture flowchart

```mermaid
flowchart TD
    subgraph Ingestion
        A[PDF, Markdown, and text files] --> B[Load and extract text]
        B --> C[Split into overlapping chunks]
        C --> D[Create dense embeddings]
        D --> E[(Chroma vector index)]
    end

    subgraph Question and summary
        F[Ask a question or request a summary] --> G[Retrieve relevant chunks]
        E --> H[Semantic vector search]
        G --> H
        E --> I[BM25 keyword search]
        G --> I
        H --> J[Reciprocal-rank fusion]
        I --> J
        J --> K[Grounded LLM response]
        K --> L[Answer or summary with source citations]
    end
```

## Setup (Windows PowerShell)

Requires Python 3.10 or newer and an OpenAI API key.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, then add supported documents under `data\documents\`.

## Usage

```powershell
hybrid-rag ingest
hybrid-rag ask "What are the main risks described in these documents?"
hybrid-rag summarize
hybrid-rag summarize --query "Summarize the project milestones"
```

You can also run the CLI without installing its entry point:

```powershell
python -m rag_app ingest
```

The local vector index is saved in `data\chroma\`. Re-running `ingest` replaces the collection with the current contents of `data\documents\`; an empty or unsupported-only directory is rejected rather than clearing the index.

## Configuration

All settings can be changed in `.env`. See `.env.example` for model names, storage paths, chunk sizes, and retrieval settings. `RAG_CANDIDATE_K` controls how many results each retriever contributes before fusion; `RAG_TOP_K` controls how many fused results are sent to the language model.

## Project layout

```text
.
├── data/
│   └── documents/
├── src/
│   └── rag_app/
│       ├── answering.py
│       ├── cli.py
│       ├── config.py
│       ├── ingestion.py
│       └── retrieval.py
└── tests/
    └── test_retrieval.py
```
