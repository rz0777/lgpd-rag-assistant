from src import config
from src.llm.base import LLMProvider
from src.models import Answer
from src.prompts import NOT_FOUND, SYSTEM_PROMPT, build_user_prompt
from src.textutils import has_foreign_script
from src.retrieval import search_with_rewrite

LANGUAGE_RETRY_NOTE = (
    "\n\nATENÇÃO: sua resposta anterior saiu em outro idioma. "
    "Responda APENAS em português do Brasil."
)
LANGUAGE_FAILURE = "Não consegui gerar a resposta em português. Tente reformular a pergunta."


class RagPipeline:
    def __init__(self, retriever, llm: LLMProvider, min_score: float = config.MIN_SCORE, rewriter=None):
        self.retriever = retriever
        self.llm = llm
        self.min_score = min_score
        self.rewriter = rewriter

    def ask(self, question: str) -> Answer:
        found, query = search_with_rewrite(question, self.retriever, self.rewriter)
        hits = [h for h in found if h.score >= self.min_score]
        if not hits:
            return Answer(text=NOT_FOUND, hits=[], query=query)

        user_prompt = build_user_prompt(question, hits)  # o modelo vê a pergunta original
        text = self.llm.generate(SYSTEM_PROMPT, user_prompt)
        if has_foreign_script(text):
            text = self.llm.generate(SYSTEM_PROMPT, user_prompt + LANGUAGE_RETRY_NOTE)
            if has_foreign_script(text):
                text = LANGUAGE_FAILURE
        return Answer(text=text, hits=hits, query=query)