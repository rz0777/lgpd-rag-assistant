import ollama

from src import config


class OllamaProvider:
    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST):
        self.model = model
        self.client = ollama.Client(host=host)

    def generate(self, system: str, user: str) -> str:
        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options={"temperature": 0.1, "num_ctx": 8192, "seed": 42},
        )
        return response["message"]["content"]