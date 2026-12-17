import argparse
from lib.augmented_generation import AugmentedGeneration
from lib.hybrid_search import HybridSearch
from lib.search_utils import load_movies

def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser(
        "summarize",
        help="Summarize multiple search results",
    )
    summarize_parser.add_argument(
        "query",
        type=str,
        help="Search query for summarization",
    )
    summarize_parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of search results to summarize",
    )
    citations_parser = subparsers.add_parser(
        "citations",
        help="Answer a query with citations",
    )
    citations_parser.add_argument("query", type=str)
    citations_parser.add_argument("--limit", type=int, default=5)

    question_parser = subparsers.add_parser(
        "question",
        help="Answer a question using retrieved movies",
    )

    question_parser.add_argument("question", type=str)
    question_parser.add_argument("--limit", type=int, default=5)

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query

            documents = load_movies()
            hybrid = HybridSearch(documents)
            rag = AugmentedGeneration(hybrid)

            results, answer = rag.generate_answer(query)

            print("Search Results:")
            for result in results:
                print(f"- {result['document']['title']}")

            print("\nRAG Response:")
            print(answer or "No response generated.")

        case "summarize":
            query = args.query

            documents = load_movies()
            hybrid = HybridSearch(documents)
            rag = AugmentedGeneration(hybrid)

            results, summary = rag.summarize(
                query,
                limit=args.limit,
            )

            print("Search Results:")
            for result in results:
                print(f"  - {result['document']['title']}")

            print("\nLLM Summary:")
            print(summary or "No summary generated.")
        case "citations":
            movies = load_movies()
            hybrid_search = HybridSearch(movies)
            augmented_generation = AugmentedGeneration(hybrid_search)

            results, answer = augmented_generation.answer_with_citations(
                args.query,
                limit=args.limit,
            )

            print("\nSearch Results:")
            for result in results:
                print(f"  - {result['document']['title']}")

            print("\nLLM Answer:")
            print(answer)
        case "question":
            movies = load_movies()
            hybrid_search = HybridSearch(movies)
            augmented_generation = AugmentedGeneration(hybrid_search)

            results, answer = augmented_generation.answer_question(
                args.question,
                limit=args.limit,
            )

            print("\nSearch Results:")
            for result in results:
                print(f"  - {result['document']['title']}")

            print("\nAnswer:")
            print(answer)

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()