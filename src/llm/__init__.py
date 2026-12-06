from src import config
from src.llm.base import LLMProvider


def get_provider(name: str | None = None) -> LLMProvider:
    name = (name or config.LLM_PROVIDER).lower()
    if name == "ollama":
        # import dentro do if: quem usa só um provedor não precisa do pacote do outro
        from src.llm.ollama_provider import OllamaProvider
        return OllamaProvider()
    raise ValueError(f"Provedor desconhecido: {name}")