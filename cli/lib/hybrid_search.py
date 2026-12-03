
import os

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch
from dotenv import load_dotenv
from openai import OpenAI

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

    def spell_correct_query(self, query: str) -> str:
        load_dotenv()

        api_key = os.environ.get("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        prompt = f"""Fix any spelling errors in the user-provided movie search query below.
        Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
        Preserve punctuation and capitalization unless a change is required for a typo fix.
        If there are no spelling errors, or if you're unsure, output the original query unchanged.
        Output only the final query text, nothing else.
        User query: "{query}"
        """

        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        enhanced_query = response.choices[0].message.content

        return enhanced_query.strip() if enhanced_query else query

    def rewrite_query(self, query: str) -> str:
        load_dotenv()

        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable not set")
        client = OpenAI(base_url="https://openrouter.ai/api/v1",
                        api_key=api_key)
        prompt = f"""Rewrite the user-provided movie search query below to be more specific and searchable.

           Consider:
           - Common movie knowledge (famous actors, popular films)
           - Genre conventions (horror = scary, animation = cartoon)
           - Keep the rewritten query concise (under 10 words)
           - It should be a Google-style search query, specific enough to yield relevant results
           - Don't use boolean logic

           Examples:
           - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
           - "movie about bear in london with marmalade" -> "Paddington London marmalade"
           - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

           If you cannot improve the query, output the original unchanged.
           Output only the rewritten query text, nothing else.

           User query: "{query}"
           """
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )
        enhanced_query = response.choices[0].message.content

        return enhanced_query.strip() if enhanced_query else query

    def expand_query(self, query: str) -> str:
        load_dotenv()

        api_key = os.environ.get("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        prompt = f"""Expand the user-provided movie search query below with related terms.

        Add synonyms and related concepts that might appear in movie descriptions.
        Keep expansions relevant and focused.
        Output only the additional terms; they will be appended to the original query.

        Examples:
        - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
        - "action movie with bear" -> "action thriller bear chase fight adventure"
        - "comedy with bear" -> "comedy funny bear humor lighthearted"

        User query: "{query}"
        """

        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        expanded_terms = response.choices[0].message.content

        if not expanded_terms:
            return query

        return f"{query} {expanded_terms.strip()}"