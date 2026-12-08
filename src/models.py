from dataclasses import dataclass


@dataclass
class Hit:
    text: str
    article: str
    page_start: int
    page_end: int
    score: float  # similaridade de cosseno: 1.0 = idêntico


@dataclass
class Answer:
    text: str
    hits: list[Hit]
    query: str = ""  # consulta usada na busca (pode diferir da pergunta)