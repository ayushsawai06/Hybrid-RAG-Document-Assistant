from collections.abc import Sequence
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi

from rag_app.config import Settings
from rag_app.ingestion import split_documents


def create_vector_store(settings: Settings) -> Chroma:
    settings.vector_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection,
        embedding_function=OpenAIEmbeddings(model=settings.embedding_model),
        persist_directory=str(settings.vector_dir),
    )


def index_documents(
    documents: list[Document], settings: Settings
) -> int:
    chunks = split_documents(documents, settings)
    if not chunks:
        raise ValueError("No text could be extracted from the supported documents.")

    vector_store = create_vector_store(settings)
    existing_ids = vector_store.get(include=["metadatas"])["ids"]
    new_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    vector_store.add_documents(
        chunks,
        ids=new_ids,
    )
    stale_ids = list(set(existing_ids) - set(new_ids))
    if stale_ids:
        vector_store.delete(ids=stale_ids)
    return len(chunks)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Document]],
    limit: int,
    constant: int = 60,
) -> list[Document]:
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}
    for ranked_list in ranked_lists:
        for rank, document in enumerate(ranked_list, start=1):
            key = document.metadata.get("chunk_id")
            if not key:
                key = f"{document.metadata.get('source', '')}:{document.page_content}"
            scores[key] = scores.get(key, 0.0) + 1.0 / (constant + rank)
            documents[key] = document
    ranked_keys = sorted(scores, key=scores.get, reverse=True)
    return [documents[key] for key in ranked_keys[:limit]]


def retrieve(query: str, settings: Settings) -> list[Document]:
    vector_store = create_vector_store(settings)
    stored = vector_store.get(include=["documents", "metadatas"])
    if not stored["documents"]:
        raise ValueError("The vector index is empty. Run `hybrid-rag ingest` first.")

    indexed_documents = [
        Document(page_content=text, metadata=metadata or {})
        for text, metadata in zip(stored["documents"], stored["metadatas"])
        if text is not None
    ]
    semantic = vector_store.as_retriever(
        search_kwargs={"k": settings.candidate_k}
    ).invoke(query)
    tokenized_documents = [
        re.findall(r"\w+", document.page_content.casefold())
        for document in indexed_documents
    ]
    lexical_index = BM25Okapi(tokenized_documents)
    lexical_scores = lexical_index.get_scores(
        re.findall(r"\w+", query.casefold())
    )
    lexical_order = sorted(
        range(len(lexical_scores)),
        key=lexical_scores.__getitem__,
        reverse=True,
    )
    lexical = [
        indexed_documents[index]
        for index in lexical_order[: settings.candidate_k]
    ]
    return reciprocal_rank_fusion(
        [semantic, lexical],
        limit=settings.top_k,
        constant=settings.rrf_constant,
    )
