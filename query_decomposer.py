"""
Query Decomposer — breaks complex questions into simpler sub-questions.
Each sub-question is answered independently then synthesised.
"""

import json
from langchain_anthropic import ChatAnthropic


DECOMPOSE_PROMPT = """You are an expert at breaking down complex questions.

Given a question, decompose it into 2-4 simpler sub-questions that together
cover the full answer. Return ONLY a JSON array of strings. No explanation.

Example:
Input:  "What are the differences between transformers and RNNs for NLP tasks?"
Output: ["What is a transformer in NLP?", "What is an RNN in NLP?",
         "How do transformers handle long-range dependencies vs RNNs?",
         "What are typical NLP tasks where transformers outperform RNNs?"]

Now decompose:
Input: "{question}"
Output:"""


class QueryDecomposer:
    """
    Uses an LLM to decompose a complex question into sub-questions.
    Falls back to the original question on any parsing error.
    """

    def __init__(self, llm: ChatAnthropic):
        self.llm = llm

    def decompose(self, question: str) -> list[str]:
        """
        Returns a list of sub-questions, or [question] if decomposition
        is unnecessary or fails.
        """
        prompt = DECOMPOSE_PROMPT.format(question=question)
        try:
            response = self.llm.invoke(prompt)
            text = response.content.strip()
            sub_questions = json.loads(text)
            if isinstance(sub_questions, list) and len(sub_questions) > 1:
                print(f"[decomposer] {len(sub_questions)} sub-questions generated.")
                return sub_questions
        except Exception as exc:
            print(f"[decomposer] Falling back to original question ({exc}).")
        return [question]
