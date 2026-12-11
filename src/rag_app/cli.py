import argparse
import os
import sys

from rag_app.answering import answer_question, summarize_documents
from rag_app.config import get_settings
from rag_app.ingestion import load_documents
from rag_app.retrieval import index_documents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag",
        description="Ask questions and create cited summaries from your documents.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="Index documents from the configured directory.")

    ask_parser = commands.add_parser("ask", help="Ask a question about indexed documents.")
    ask_parser.add_argument("question", help="Question to answer.")

    summary_parser = commands.add_parser(
        "summarize", help="Summarize retrieved information from indexed documents."
    )
    summary_parser.add_argument(
        "--query",
        default="Summarize the key topics, findings, and conclusions in the documents",
        help="Focus the summary on this query.",
    )
    return parser


def main() -> None:
    try:
        args = build_parser().parse_args()
        settings = get_settings()
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY in .env before using the app.")

        if args.command == "ingest":
            documents = load_documents(settings.documents_dir)
            if not documents:
                raise ValueError(
                    f"No supported PDF, Markdown, or text files found in "
                    f"{settings.documents_dir}."
                )
            chunk_count = index_documents(documents, settings)
            print(
                f"Indexed {len(documents)} document pages into {chunk_count} chunks."
            )
        elif args.command == "ask":
            print(answer_question(args.question, settings))
        else:
            print(summarize_documents(args.query, settings))
    except (FileNotFoundError, ValueError, UnicodeDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
