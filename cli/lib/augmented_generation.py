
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
