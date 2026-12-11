import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag_app.config import Settings


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


def load_documents(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Document directory does not exist: {directory}")

    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    documents: list[Document] = []
    for path in files:
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            loaded = [
                Document(
                    page_content=page.extract_text() or "",
                    metadata={"page": page_number},
                )
                for page_number, page in enumerate(reader.pages)
            ]
        else:
            loaded = [
                Document(
                    page_content=path.read_text(encoding="utf-8-sig"),
                    metadata={},
                )
            ]
        for document in loaded:
            document.metadata["source"] = str(path.resolve())
            document.metadata["source_name"] = str(path.relative_to(directory))
        documents.extend(loaded)
    return documents


def split_documents(
    documents: list[Document], settings: Settings
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        identity = "\0".join(
            (
                chunk.metadata.get("source", ""),
                str(chunk.metadata.get("page", "")),
                str(chunk.metadata.get("start_index", "")),
                chunk.page_content,
            )
        )
        chunk.metadata["chunk_id"] = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()
    return chunks
