from src.models import Hit
from src.pipeline import RagPipeline
from src.prompts import build_user_prompt
from src.prompts import SYSTEM_PROMPT


class FakeRetriever:
    def search(self, question):
        return [Hit("Art. 7º O tratamento...", "7", 3, 3, 0.9)]

class SequenceLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def generate(self, system, user):
        self.calls += 1
        return self.replies.pop(0)

class SpyRetriever:
    def __init__(self):
        self.queries = []

    def search(self, question):
        self.queries.append(question)
        return [Hit("texto", "7", 3, 3, 0.9)]


class UpperRewriter:
    def rewrite(self, question):
        return question.upper()


class FakeLLM:
    def __init__(self):
        self.last_user = None

    def generate(self, system, user):
        self.last_user = user
        return "resposta falsa [Art. 7]"

def test_searches_with_both_queries_but_answers_original_question():
    retriever, llm = SpyRetriever(), FakeLLM()
    answer = RagPipeline(retriever, llm, min_score=0.0, rewriter=UpperRewriter()).ask("oi")
    assert retriever.queries == ["oi", "OI"]  # a original E a reescrita
    assert "Pergunta: oi" in llm.last_user
    assert answer.query == "OI"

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

def test_low_similarity_skips_llm():
    llm = FakeLLM()
    answer = RagPipeline(FakeRetriever(), llm, min_score=0.95).ask("capital da França?")
    assert answer.hits == []
    assert llm.last_user is None  # o LLM nunca foi chamado

def test_system_prompt_has_no_unfilled_placeholder():
    # regressão do bug: faltou o "f" na f-string e o {NOT_FOUND} foi literal
    assert "{NOT_FOUND}" not in SYSTEM_PROMPT


def test_retries_when_answer_is_not_portuguese():
    llm = SequenceLLM(["这是中文回答", "resposta em português [Art. 7]"])
    answer = RagPipeline(FakeRetriever(), llm, min_score=0.0).ask("pergunta")
    assert answer.text.startswith("resposta em português")
    assert llm.calls == 2


def test_gives_up_after_second_foreign_answer():
    llm = SequenceLLM(["这是中文", "もう一度"])
    answer = RagPipeline(FakeRetriever(), llm, min_score=0.0).ask("pergunta")
    assert "português" in answer.text