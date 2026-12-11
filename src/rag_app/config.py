from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    chat_model: str
    embedding_model: str
    data_dir: Path
    collection: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    candidate_k: int
    rrf_constant: int

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "chroma"


def get_settings() -> Settings:
    load_dotenv()
    data_dir = Path(os.getenv("RAG_DATA_DIR", "data")).expanduser()
    if not data_dir.is_absolute():
        data_dir = Path.cwd() / data_dir

    settings = Settings(
        chat_model=os.getenv("RAG_CHAT_MODEL", "gpt-4o-mini"),
        embedding_model=os.getenv(
            "RAG_EMBEDDING_MODEL", "text-embedding-3-small"
        ),
        data_dir=data_dir,
        collection=os.getenv("RAG_COLLECTION", "documents"),
        chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "150")),
        top_k=int(os.getenv("RAG_TOP_K", "6")),
        candidate_k=int(os.getenv("RAG_CANDIDATE_K", "12")),
        rrf_constant=int(os.getenv("RAG_RRF_CONSTANT", "60")),
    )
    if settings.chunk_size <= 0:
        raise ValueError("RAG_CHUNK_SIZE must be greater than zero.")
    if settings.chunk_overlap < 0 or settings.chunk_overlap >= settings.chunk_size:
        raise ValueError(
            "RAG_CHUNK_OVERLAP must be non-negative and smaller than chunk size."
        )
    if settings.top_k <= 0 or settings.candidate_k <= 0:
        raise ValueError("RAG_TOP_K and RAG_CANDIDATE_K must be greater than zero.")
    if settings.rrf_constant < 0:
        raise ValueError("RAG_RRF_CONSTANT must be non-negative.")
    return settings
