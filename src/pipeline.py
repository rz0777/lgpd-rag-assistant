from src.llm.base import LLMProvider
from src.models import Answer
from src.prompts import SYSTEM_PROMPT, build_user_prompt


class RagPipeline:
    def __init__(self, retriever, llm: LLMProvider) -> None:
        self.retriever = retriever
        self.llm = llm

    def ask(self, question: str) -> Answer:
        hits = self.retriever.search(question)
        text = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(question, hits))
        return Answer(text=text, hits=hits)