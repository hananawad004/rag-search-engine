
import argparse
import json

from lib.hybrid_search import HybridSearch
from lib.search_utils import load_movies


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    if limit <= 0:
        parser.error("--limit must be greater than 0")

    with open("./data/golden_dataset.json", "r", encoding="utf-8") as file:
        golden_dataset = json.load(file)

    documents = load_movies()
    hybrid_search = HybridSearch(documents)

    print(f"k={limit}\n")

    for test_case in golden_dataset["test_cases"]:
        query = test_case["query"]
        relevant_docs = set(test_case["relevant_docs"])

        results = hybrid_search.rrf_search(
            query,
            k=60,
            limit=limit,
        )

        retrieved_titles = [
            result["document"]["title"] for result in results
        ]

        relevant_retrieved = [
            title for title in retrieved_titles if title in relevant_docs
        ]

        precision = len(relevant_retrieved) / limit
        recall = len(relevant_retrieved) / len(relevant_docs)
        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0
        )

        print(f"- Query: {query}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Recall@{limit}: {recall:.4f}")
        print(f"  - F1 Score: {f1_score:.4f}")
        print(f"  - Retrieved: {', '.join(retrieved_titles)}")
        print(f"  - Relevant: {', '.join(relevant_retrieved)}")
        print()


if __name__ == "__main__":
    main()
