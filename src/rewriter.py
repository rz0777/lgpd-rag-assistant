"""Reescreve a pergunta como consulta de busca (corrige typos, tira ruído)."""
from src.llm.base import LLMProvider
from src.textutils import has_foreign_script

REWRITE_SYSTEM = """Você transforma perguntas em consultas de busca para encontrar artigos da Lei Geral de Proteção de Dados (Lei 13.709).

Regras:
- Corrija erros de digitação.
- Remova a sigla "LGPD", saudações e palavras de enchimento.
- Mantenha os termos jurídicos relevantes.
- Se a pergunta não tiver relação com proteção de dados, devolva-a SEM alterações.
- Responda APENAS com a consulta, em português, em uma linha, sem explicações.

Exemplos:
Pergunta: me explica como funciona a revogassão do consentimeto
Consulta: revogação do consentimento pelo titular
Pergunta: a LGPD obriga empresa a ter política de privacidade?
Consulta: dever do controlador de informar o titular sobre o tratamento de dados
Pergunta: Como instalar o Windows?
Consulta: Como instalar o Windows?"""

MAX_QUERY_CHARS = 200


class QueryRewriter:
    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def rewrite(self, question: str) -> str:
        try:
            raw = self.llm.generate(REWRITE_SYSTEM, f"Pergunta: {question}\nConsulta:")
        except Exception:  # Ollama fora do ar etc.: a busca segue com a original
            return question
        lines = raw.strip().splitlines()
        query = lines[0].removeprefix("Consulta:").strip().strip('"') if lines else ""
        if not query or len(query) > MAX_QUERY_CHARS or has_foreign_script(query):
            return question
        return query