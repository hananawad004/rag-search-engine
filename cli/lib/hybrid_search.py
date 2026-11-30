
import os

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch


def normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if min_score == max_score:
        return [1.0] * len(scores)

    return [
        (score - min_score) / (max_score - min_score)
        for score in scores
    ]


def hybrid_score(
    bm25_score: float,
    semantic_score: float,
    alpha: float = 0.5
) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score

def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)

class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(
        self,
        query: str,
        alpha: float,
        limit: int = 5
    ) -> list[dict]:

        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        bm25_scores = normalize([result[1] for result in bm25_results])
        semantic_scores = normalize([result["score"] for result in semantic_results])

        results = {}

        # Add BM25 results
        for result, score in zip(bm25_results, bm25_scores):
            doc_id, _, document = result

            results[doc_id] = {
                "document": document,
                "bm25_score": score,
                "semantic_score": 0.0,
            }

        # Add Semantic results
        for result, score in zip(semantic_results, semantic_scores):
            doc_id = result["id"]

            results.setdefault(doc_id, {
                "document": self.semantic_search.document_map[doc_id],
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            })

            results[doc_id]["semantic_score"] = score

        # Calculate hybrid scores
        for result in results.values():
            result["hybrid_score"] = hybrid_score(
                result["bm25_score"],
                result["semantic_score"],
                alpha
            )

        # Sort by hybrid score
        return sorted(
            results.values(),
            key=lambda result: result["hybrid_score"],
            reverse=True
        )

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        bm25_results = self._bm25_search(query, limit*500)
        semantic_results = self.semantic_search.search_chunks(query, limit*500)

        results = {}

        # Add BM25 ranks
        for rank, result in enumerate(bm25_results, start=1):
            doc_id, _, document = result

            results[doc_id] = {
                "document": document,
                "bm25_rank": rank,
                "semantic_rank": None,
                "rrf_score": rrf_score(rank, k),
            }

        # Add Semantic ranks
        for rank, result in enumerate(semantic_results, start=1):
            doc_id = result["id"]

            results.setdefault(doc_id, {
                "document": self.semantic_search.document_map[doc_id],
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            })

            results[doc_id]["semantic_rank"] = rank
            results[doc_id]["rrf_score"] += rrf_score(rank, k)

        # Sort by RRF score
        return sorted(
            results.values(),
            key=lambda result: result["rrf_score"],
            reverse=True
        )
