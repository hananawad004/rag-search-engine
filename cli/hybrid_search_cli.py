import argparse

from lib.hybrid_search import *
from lib.search_utils import *
def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers=parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser =subparsers.add_parser("normalize", help="Normalize a list of scores")
    normalize_parser.add_argument("scores", nargs="*", type=float)

    weighted_parser = subparsers.add_parser("weighted-search")
    weighted_parser.add_argument("query", type=str)
    weighted_parser.add_argument("--alpha", type=float, default=0.5)
    weighted_parser.add_argument("--limit", type=int, default=5)

    rrf_parser = subparsers.add_parser("rrf-search")
    rrf_parser.add_argument("query", type=str)
    rrf_parser.add_argument("-k", type=int, default=60)
    rrf_parser.add_argument("--limit", type=int, default=5)
    rrf_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite", "expand"],
        help="Query enhancement method",
    )
    args = parser.parse_args()

    match args.command:
        case "normalize":
            scores= normalize(args.scores)
            for score in scores:
                print(f"* {score:.4f}")
        case "weighted-search":
            documents = load_movies()
            hybrid = HybridSearch(documents)

            results = hybrid.weighted_search(
                args.query,
                args.alpha,
                args.limit
            )

            for i, result in enumerate(results[:args.limit], start=1):
                document = result["document"]

                print(f"{i}. {document['title']}")
                print(f"  Hybrid Score: {result['hybrid_score']:.3f}")
                print(
                    f"  BM25: {result['bm25_score']:.3f}, "
                    f"Semantic: {result['semantic_score']:.3f}"
                )
                print(f"  {document['description'][:200]}...")
                print()
        case "rrf-search":
            documents = load_movies()
            hybrid = HybridSearch(documents)
            query = args.query
            if args.enhance == "spell":
                enhanced_query = hybrid.spell_correct_query(query)

            elif args.enhance == "rewrite":
                enhanced_query = hybrid.rewrite_query(query)
            elif args.enhance == "expand":
                enhanced_query = hybrid.expand_query(query)
            else:
                enhanced_query = query

            if enhanced_query != query:
                print(
                    f"Enhanced query ({args.enhance}): '{query}' -> '{enhanced_query}'\n"
                )
            query = enhanced_query
            results = hybrid.rrf_search(
                query,
                args.k,
                args.limit
            )

            for i, result in enumerate(results[:args.limit], start=1):
                document = result["document"]

                print(f"{i}. {document['title']}")
                print(f"  RRF Score: {result['rrf_score']:.3f}")
                print(
                    f"  BM25 Rank: {result['bm25_rank']}, "
                    f"Semantic Rank: {result['semantic_rank']}"
                )
                print(f"  {document['description'][:200]}...")
                print()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()