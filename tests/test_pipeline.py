from src.models import Hit
from src.pipeline import RagPipeline
from src.prompts import build_user_prompt


class FakeRetriever:
    def search(self, question):
        return [Hit("Art. 7º O tratamento...", "7", 3, 3, 0.9)]


class FakeLLM:
    def __init__(self):
        self.last_user = None

    def generate(self, system, user):
        self.last_user = user
        return "resposta falsa [Art. 7]"


def test_pipeline_returns_answer_and_hits():
    llm = FakeLLM()
    answer = RagPipeline(FakeRetriever(), llm).ask("Quando posso tratar dados?")
    assert answer.text == "resposta falsa [Art. 7]"
    assert answer.hits[0].article == "7"


def test_prompt_contains_question_and_article_label():
    hits = [Hit("texto", "18", 5, 5, 0.8)]
    prompt = build_user_prompt("Quais direitos?", hits)
    assert "Quais direitos?" in prompt
    assert "[Art. 18 | pág. 5]" in prompt