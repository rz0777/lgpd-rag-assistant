from src import config
from src.llm import get_provider
from src.pipeline import RagPipeline
from src.retriever import Retriever
from src.rewriter import QueryRewriter


def build_pipeline() -> RagPipeline:
    llm = get_provider()
    rewriter = QueryRewriter(llm) if config.USE_REWRITE else None
    return RagPipeline(Retriever(), llm, rewriter=rewriter)