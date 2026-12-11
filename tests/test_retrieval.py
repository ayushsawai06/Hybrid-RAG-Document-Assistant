from langchain_core.documents import Document

from rag_app.config import Settings
from rag_app.ingestion import load_documents, split_documents
from rag_app.retrieval import reciprocal_rank_fusion


def test_load_and_split_text_document(tmp_path):
    document_dir = tmp_path / "documents"
    document_dir.mkdir()
    (document_dir / "notes.txt").write_text(
        "Hybrid retrieval combines semantic and keyword search.",
        encoding="utf-8",
    )
    settings = Settings(
        chat_model="test",
        embedding_model="test",
        data_dir=tmp_path,
        collection="test",
        chunk_size=20,
        chunk_overlap=2,
        top_k=2,
        candidate_k=3,
        rrf_constant=60,
    )

    documents = load_documents(document_dir)
    chunks = split_documents(documents, settings)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"].endswith("notes.txt") for chunk in chunks)
    assert all(chunk.metadata["source_name"] == "notes.txt" for chunk in chunks)
    assert all(chunk.metadata["chunk_id"] for chunk in chunks)


def test_reciprocal_rank_fusion_combines_rankings_and_deduplicates_chunks():
    first = Document(page_content="alpha", metadata={"chunk_id": "alpha"})
    second = Document(page_content="beta", metadata={"chunk_id": "beta"})
    duplicate = Document(page_content="alpha", metadata={"chunk_id": "alpha"})

    fused = reciprocal_rank_fusion(
        [[first, second], [duplicate]],
        limit=2,
    )

    assert [document.metadata["chunk_id"] for document in fused] == [
        "alpha",
        "beta",
    ]


def test_reciprocal_rank_fusion_obeys_result_limit():
    documents = [
        Document(page_content=str(index), metadata={"chunk_id": str(index)})
        for index in range(3)
    ]

    fused = reciprocal_rank_fusion([documents], limit=2)

    assert len(fused) == 2
