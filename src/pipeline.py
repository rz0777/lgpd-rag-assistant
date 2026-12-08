import re

from src import config
from src.llm.base import LLMProvider
from src.models import Answer
from src.prompts import NOT_FOUND, SYSTEM_PROMPT, build_user_prompt

# hiragana/katakana, ideogramas CJK e hangul
FOREIGN_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")

LANGUAGE_RETRY_NOTE = (
    "\n\nATENÇÃO: sua resposta anterior saiu em outro idioma. "
    "Responda APENAS em português do Brasil."
)
LANGUAGE_FAILURE = "Não consegui gerar a resposta em português. Tente reformular a pergunta."


class RagPipeline:
    def __init__(self, retriever, llm: LLMProvider, min_score: float = config.MIN_SCORE):
        self.retriever = retriever
        self.llm = llm
        self.min_score = min_score

    def ask(self, question: str) -> Answer:
        hits = [h for h in self.retriever.search(question) if h.score >= self.min_score]
        if not hits:
            return Answer(text=NOT_FOUND, hits=[])

        user_prompt = build_user_prompt(question, hits)
        text = self.llm.generate(SYSTEM_PROMPT, user_prompt)
        if FOREIGN_SCRIPT_RE.search(text):  # uma segunda chance
            text = self.llm.generate(SYSTEM_PROMPT, user_prompt + LANGUAGE_RETRY_NOTE)
            if FOREIGN_SCRIPT_RE.search(text):
                text = LANGUAGE_FAILURE
        return Answer(text=text, hits=hits)