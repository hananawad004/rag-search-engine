import os
import time
import json
import logging
from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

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

    def rrf_search(
            self,
            query: str,
            k: int = 60,
            limit: int = 5,
            rerank_method: str | None = None,
    ) -> list[dict]:

        logger.debug("Query received by RRF search: %s", query)

        search_limit = limit * 5 if rerank_method else limit

        bm25_results = self._bm25_search(query, search_limit * 500)
        semantic_results = self.semantic_search.search_chunks(
            query, search_limit * 500
        )

        results = {}

        for rank, result in enumerate(bm25_results, start=1):
            doc_id, _, document = result

            results[doc_id] = {
                "id": doc_id,
                "document": document,
                "bm25_rank": rank,
                "semantic_rank": None,
                "rrf_score": rrf_score(rank, k),
            }

        for rank, result in enumerate(semantic_results, start=1):
            doc_id = result["id"]

            results.setdefault(doc_id, {
                "id": doc_id,
                "document": self.semantic_search.document_map[doc_id],
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            })

            results[doc_id]["semantic_rank"] = rank
            results[doc_id]["rrf_score"] += rrf_score(rank, k)


        sorted_results = sorted(
            results.values(),
            key=lambda result: result["rrf_score"],
            reverse=True,
        )

        # Log results after RRF search
        logger.debug(
            "Results after RRF search: %s",
            [
                {
                    "title": result["document"]["title"],
                    "rrf_score": result["rrf_score"],
                }
                for result in sorted_results[:search_limit]
            ],
        )

        if rerank_method:
            sorted_results = sorted_results[:search_limit]

            if rerank_method == "individual":
                sorted_results = self.individual_rerank(
                    query, sorted_results
                )

            elif rerank_method == "batch":
                sorted_results = self.batch_rerank(
                    query, sorted_results
                )

            elif rerank_method == "cross_encoder":
                sorted_results = self.cross_encoder_rerank(
                    query, sorted_results
                )

        final_results = sorted_results[:limit]

        # Log final results after re-ranking
        logger.debug(
            "Final results after re-ranking: %s",
            [
                {
                    "title": result["document"]["title"],
                    "rerank_score": result.get(
                        "cross_encoder_score",
                        result.get("rerank_score", result.get("rerank_rank")),
                    ),
                }
                for result in final_results
            ],
        )

        return final_results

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
        logger.debug("Query after spell correction: %s", enhanced_query)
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
        logger.debug("Query after rewriting: %s", enhanced_query)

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
        enhanced_query = f"{query} {expanded_terms.strip()}"

        logger.debug("Query after expansion: %s", enhanced_query)
        return enhanced_query

    def individual_rerank(self, query: str, results: list[dict]) -> list[dict]:
        load_dotenv()

        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        for i, result in enumerate(results):
            doc = result["document"]

            prompt = f"""Rate how well this movie matches the search query.

    Query: "{query}"
    Movie: {doc.get("title", "")} - {doc.get("description", "")}

    Consider:
    - Direct relevance to query
    - User intent (what they're looking for)
    - Content appropriateness

    Rate 0-10 (10 = perfect match).
    Output ONLY the number in your response, no other text or explanation.

    Score:"""

            for attempt in range(3):
                try:
                    if i > 0 or attempt > 0:
                        time.sleep(3)

                    response = client.chat.completions.create(
                        model="openrouter/free",
                        messages=[
                            {"role": "user", "content": prompt}
                        ],
                    )

                    content = response.choices[0].message.content
                    score = float(content.strip())

                    if not 0 <= score <= 10:
                        raise ValueError("Score must be between 0 and 10")

                    result["rerank_score"] = score
                    break

                except Exception:
                    if attempt == 2:
                        result["rerank_score"] = 0.0

        return sorted(
            results,
            key=lambda result: result["rerank_score"],
            reverse=True,
        )

    def batch_rerank(self, query: str, results: list[dict]) -> list[dict]:
        load_dotenv()

        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        doc_list_str = "\n\n".join(
            f"ID: {result['id']}\n"
            f"Title: {result['document'].get('title', '')}\n"
            f"Description: {result['document'].get('description', '')}"
            for result in results
        )

        prompt = f"""Rank the movies listed below by relevance to the following search query.

    Query: "{query}"

    Movies:
    {doc_list_str}

    Return the movie IDs in order of relevance, best match first.

    Your response must be a raw JSON array of integers.
    Do not wrap the JSON in Markdown. Do not use a ```json code block.
    Do not include any explanatory text.

    For example:
    [75, 12, 34, 2, 1]

    Ranking:"""

        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {"role": "user", "content": prompt}
            ],
        )

        content = response.choices[0].message.content
        ranked_ids = json.loads(content.strip())

        # Convert ranked IDs into integers
        ranked_ids = [int(movie_id) for movie_id in ranked_ids]

        # Create a map of movie IDs to their new ranks
        rank_map = {
            movie_id: rank
            for rank, movie_id in enumerate(ranked_ids, start=1)
        }

        # Assign new ranks to the results
        for result in results:
            result["rerank_rank"] = rank_map.get(result["id"])

        # Sort results by the new rank
        sorted_results = sorted(
            results,
            key=lambda result: (
                result["rerank_rank"] is None,
                result["rerank_rank"] or float("inf"),
            ),
        )

        # Assign ranks to any missing movies
        for rank, result in enumerate(sorted_results, start=1):
            if result["rerank_rank"] is None:
                result["rerank_rank"] = rank

        return sorted_results
    def cross_encoder_rerank(self, query: str, results: list[dict]) -> list[dict]:
        pairs=[]
        for result in results:
            doc = result["document"]
            pairs.append([query, f"{doc.get('title', '')} - {doc.get('description', '')}"])

        cross_encoder = CrossEncoder(
          "cross-encoder/ms-marco-TinyBERT-L2-v2",
           device="cpu")
        # Predict relevance scores
        scores = cross_encoder.predict(pairs)

        # Add scores to results
        for result, score in zip(results, scores):
            result["cross_encoder_score"] = float(score)

        # Sort by Cross-Encoder score
        return sorted(
            results,
            key=lambda result: result["cross_encoder_score"],
            reverse=True
        )

    def evaluate_results(
            self,
            query: str,
            results: list[dict],
    ) -> list[int]:
        load_dotenv()

        api_key = os.environ.get("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        formatted_results = [
            (
                f"{i}. {result['document'].get('title', '')}: "
                f"{result['document'].get('description', '')}"
            )
            for i, result in enumerate(results, start=1)
        ]

        prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

    Query: "{query}"

    Results:
    {chr(10).join(formatted_results)}

    Scale:
    - 3: Highly relevant
    - 2: Relevant
    - 1: Marginally relevant
    - 0: Not relevant

    Do NOT give any numbers other than 0, 1, 2, or 3.

    Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

    [2, 0, 3, 2, 0, 1]"""

        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError("LLM returned an empty evaluation response")

        scores = json.loads(content.strip())

        if (
                not isinstance(scores, list)
                or len(scores) != len(results)
                or any(
            type(score) is not int or score not in (0, 1, 2, 3)
            for score in scores
        )
        ):
            raise ValueError("LLM returned invalid evaluation scores")

        return scores
