import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # acha o pacote src

import streamlit as st

from src.llm import get_provider
from src.pipeline import RagPipeline
from src.retriever import Retriever

st.set_page_config(page_title="Assistente LGPD", page_icon="⚖️")


@st.cache_resource  # carrega modelo de embeddings e banco uma vez só
def load_pipeline() -> RagPipeline:
    return RagPipeline(Retriever(), get_provider())


def show_sources(hits) -> None:
    if not hits:
        return
    with st.expander(f"Fontes ({len(hits)} trechos)"):
        for h in hits:
            st.markdown(f"**Art. {h.article}** · pág. {h.page_start} · similaridade {h.score:.2f}")
            st.text(h.text)


st.title("⚖️ Assistente LGPD")
st.caption("Respostas baseadas no texto da Lei 13.709/2018. Roda 100% local. Não é aconselhamento jurídico.")

pipeline = load_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("hits"))

if question := st.chat_input("Pergunte algo sobre a LGPD"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Buscando nos artigos e gerando resposta..."):
            answer = pipeline.ask(question)
        st.markdown(answer.text)
        show_sources(answer.hits)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer.text, "hits": answer.hits}
    )