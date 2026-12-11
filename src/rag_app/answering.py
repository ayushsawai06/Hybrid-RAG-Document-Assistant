from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag_app.config import Settings
from rag_app.retrieval import retrieve


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer using only the supplied document excerpts. "
            "Cite factual claims with the excerpt labels exactly as shown, "
            "for example [S1]. If the excerpts do not contain the answer, "
            "say so clearly. Do not invent sources or facts.",
        ),
        ("human", "Request: {request}\n\nDocument excerpts:\n{context}"),
    ]
)


def _format_context(documents: list[Document]) -> tuple[str, list[str]]:
    source_labels: dict[tuple[str, str], str] = {}
    source_lines: list[str] = []
    excerpts: list[str] = []
    for document in documents:
        source = str(document.metadata.get("source", "Unknown source"))
        page = document.metadata.get("page")
        key = (source, str(page) if page is not None else "")
        if key not in source_labels:
            label = f"S{len(source_labels) + 1}"
            source_labels[key] = label
            display_source = document.metadata.get("source_name")
            if not display_source:
                display_source = (
                    str(Path(source)) if source != "Unknown source" else source
                )
            if page is not None:
                display_source += f", page {int(page) + 1}"
            source_lines.append(f"[{label}] {display_source}")
        excerpts.append(f"[{source_labels[key]}]\n{document.page_content}")
    return "\n\n".join(excerpts), source_lines


def _generate(request: str, documents: list[Document], settings: Settings) -> str:
    if not documents:
        raise ValueError("No relevant document excerpts were retrieved.")
    context, sources = _format_context(documents)
    response = ChatOpenAI(model=settings.chat_model, temperature=0).invoke(
        PROMPT.format_messages(request=request, context=context)
    )
    answer = str(response.content).strip()
    return f"{answer}\n\nSources:\n" + "\n".join(sources)


def answer_question(question: str, settings: Settings) -> str:
    documents = retrieve(question, settings)
    return _generate(question, documents, settings)


def summarize_documents(query: str, settings: Settings) -> str:
    documents = retrieve(query, settings)
    request = (
        "Write a concise, factual summary of the key information relevant to "
        f"this request: {query}"
    )
    return _generate(request, documents, settings)
