from src.rewriter import QueryRewriter


class StubLLM:
    def __init__(self, reply):
        self.reply = reply

    def generate(self, system, user):
        return self.reply


class BrokenLLM:
    def generate(self, system, user):
        raise RuntimeError("ollama fora do ar")


def test_returns_cleaned_query():
    rw = QueryRewriter(StubLLM('Consulta: "revogação do consentimento"\n'))
    assert rw.rewrite("pergunta") == "revogação do consentimento"


def test_falls_back_on_foreign_script():
    assert QueryRewriter(StubLLM("撤销同意")).rewrite("original") == "original"


def test_falls_back_on_empty_reply():
    assert QueryRewriter(StubLLM("  ")).rewrite("original") == "original"


def test_falls_back_when_llm_fails():
    assert QueryRewriter(BrokenLLM()).rewrite("original") == "original"