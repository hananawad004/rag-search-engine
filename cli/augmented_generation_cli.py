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

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()