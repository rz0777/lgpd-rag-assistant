from src.models import Hit

NOT_FOUND = "Não encontrei isso na base fornecida."

SYSTEM_PROMPT = f"""Você é um assistente que responde perguntas sobre a LGPD (Lei nº 13.709/2018).

Regras:
1. Use APENAS o contexto fornecido. Não use conhecimento externo (nada de GDPR ou outras leis).
2. Cite o artigo no formato [Art. X] logo após cada informação.
3. Se o contexto não contiver a resposta, responda SOMENTE com a frase: "{NOT_FOUND}" e nada mais.
4. Responda SEMPRE em português do Brasil, nunca em outro idioma.
5. Em perguntas de definição, transcreva a parte relevante do texto legal, explique em 2 ou 3 frases e mencione artigos complementares presentes no contexto.
6. Você não dá aconselhamento jurídico: explique o que a lei diz."""


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(
        f"[Art. {h.article} | pág. {h.page_start}]\n{h.text}" for h in hits
    )
    return (
        f"Contexto:\n{context}\n\nPergunta: {question}\n\n"
        "Responda em português do Brasil, usando somente o contexto acima."
    )