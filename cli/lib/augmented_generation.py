
import os

from dotenv import load_dotenv
from openai import OpenAI

from lib.hybrid_search import HybridSearch


class AugmentedGeneration:
    def __init__(self, hybrid_search: HybridSearch):
        self.hybrid_search = hybrid_search

        load_dotenv()
        api_key = os.environ.get("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable not set"
            )

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

    def generate_answer(self, query: str) -> tuple[list[dict], str]:
        # Retrieve the top 5 results
        results = self.hybrid_search.rrf_search(
            query,
            k=60,
            limit=5,
        )

        # Format retrieved documents
        docs = "\n\n".join(
            (
                f"Title: {result['document']['title']}\n"
                f"Description: {result['document']['description']}"
            )
            for result in results
        )

        prompt = f"""You are a RAG agent for Webflyx, a movie streaming service.
Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
Provide a comprehensive answer that addresses the user's query.

Query: {query}

Documents:
{docs}

Answer:"""

        response = self.client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        answer = response.choices[0].message.content

        return results, answer or ""

    def summarize(
            self, query: str, limit: int = 5
    ) -> tuple[list[dict], str]:
        results = self.hybrid_search.rrf_search(
            query,
            k=60,
            limit=limit,
        )

        docs = "\n\n".join(
            (
                f"Title: {result['document']['title']}\n"
                f"Description: {result['document']['description']}"
            )
            for result in results
        )

        prompt = f"""Provide information useful to the query below by synthesizing data from multiple search results in detail.

    The goal is to provide comprehensive information so that users know what their options are.
    Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

    This should be tailored to Webflyx users. Webflyx is a movie streaming service.

    Query: {query}

    Search results:
    {docs}

    Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:"""

        response = self.client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        summary = response.choices[0].message.content

        return results, summary or ""

    def answer_with_citations(self, query: str, limit: int = 5):
        results = self.hybrid_search.rrf_search(query, k=60, limit=limit)

        documents = "\n\n".join(
            f"[{i}] Title: {result['document']['title']}\n"
            f"Description: {result['document']['description']}"
            for i, result in enumerate(results, start=1)
        )

        prompt = f"""Answer the query below and give information based on the provided documents.

        The answer should be tailored to users of Webflyx, a movie streaming service.
        If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

        Query: {query}

        Documents:
        {documents}

        Instructions:
        - Provide a comprehensive answer that addresses the query
        - Cite sources in the format [1], [2], etc. when referencing information
        - If sources disagree, mention the different viewpoints
        - If the answer isn't in the provided documents, say "I don't have enough information"
        - Be direct and informative

        Answer:"""

        response = self.client.chat.completions.create(
            model="openrouter/free",
            messages=[{"role": "user", "content": prompt}],
        )

        answer = response.choices[0].message.content
        return results, answer or ""

    def answer_question(self, question: str, limit: int = 5):
            results = self.hybrid_search.rrf_search(
                question,
                k=60,
                limit=limit,
            )

            context = "\n\n".join(
                f"Title: {result['document']['title']}\n"
                f"Description: {result['document']['description']}"
                for result in results
            )

            prompt = f"""Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

            Question: {question}

            Documents:
            {context}

            Instructions:
            - Answer questions directly and concisely
            - Be casual and conversational
            - Don't be cringe or hype-y
            - Talk like a normal person would in a chat conversation

            Answer:"""

            response = self.client.chat.completions.create(
                model="openrouter/free",
                messages=[{"role": "user", "content": prompt}],
            )

            return results, response.choices[0].message.content or ""
