# ⚖️ Assistente LGPD (RAG 100% local)

Assistente que responde perguntas sobre a Lei Geral de Proteção de Dados (Lei 13.709/2018) citando o artigo e a página de onde tirou cada informação. Roda inteiro na máquina: sem API paga e sem enviar dados para fora.

![Demo](docs/demo.png)

> Projeto de estudo sobre RAG com um texto público. Não é aconselhamento jurídico.

## O que faz

- Indexa o PDF da lei dividindo por **artigo** (não por tamanho fixo), para que cada trecho tenha sentido completo e a citação seja precisa.
- Busca semântica local com `BAAI/bge-m3` + ChromaDB.
- Gera a resposta com um LLM local (Qwen2.5 7B via Ollama), instruído a usar só o contexto e a citar `[Art. X]`.
- Quando o contexto não tem a resposta, diz isso em vez de inventar.
- Provedor de LLM atrás de uma interface (`LLMProvider`), para trocar de modelo sem mexer no resto.
- Avaliação reproduzível da busca (Hit@k, MRR) com perguntas dentro e fora do escopo.

## Arquitetura

```mermaid
flowchart LR
  subgraph Indexação
    A["PDF da LGPD"] --> B["Chunking por artigo"] --> C["Embeddings bge-m3"] --> D[("ChromaDB")]
  end
  subgraph Pergunta
    Q["Pergunta"] --> R["Retriever top-k"] --> P["Prompt + contexto"] --> L["LLM local · Ollama"] --> S["Resposta com fontes"]
  end
  D --> R
```

## Como rodar (Windows / PowerShell)

```powershell
git clone https://github.com/rz0777/lgpd-rag-assistant.git
cd lgpd-rag-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
ollama pull qwen2.5:7b
python -m src.ingest                      # indexa o PDF (baixa o modelo de embeddings na 1ª vez)
streamlit run app/streamlit_app.py        # interface web
python -m src.ask "O que é dado pessoal sensível?"   # ou pelo terminal
```

Testado em Windows, 16 GB de RAM, RTX 5050. O texto da lei (fonte: Planalto) está em `data/`.

## Avaliação da busca

`python -m eval.run_eval --mode original|rewrite|merge`: 24 perguntas dentro do escopo (com o artigo esperado) e 9 fora do escopo.

| Modo | Hit@4 | Hit@1 | MRR |
|---|---|---|---|
| Pergunta original | 83% (20/24) | 67% (16/24) | 0.74 |
| Com reescrita pelo LLM | 88% (21/24) | 62% (15/24) | 0.74 |
| Original + reescrita combinadas | 88% (21/24) | 62% (15/24) | 0.74 |

## Decisões e o que aprendi

- **Chunking por artigo em vez de tamanho fixo:** a unidade natural de uma lei. Artigos longos são divididos por linha e o rótulo do artigo é mantido nos metadados.
- **O prompt é a barreira contra alucinação, e ele falhou de formas instrutivas.** Um `f` esquecido na f-string fez o modelo imprimir `{NOT_FOUND}` literal, e o Qwen chegou a responder em japonês. Corrigi o bug, repeti a regra de idioma no fim do prompt, adicionei uma detecção de alfabetos CJK com uma nova tentativa, e escrevi testes de regressão.
- **A similaridade de cosseno não mede relevância dentro do assunto.** Uma busca errada pontuou 0.59 e uma certa 0.55, e perguntas sobre GDPR pontuam como perguntas legítimas (0.54 a 0.64). Um limiar (`MIN_SCORE=0.37`) só serve para cortar assuntos totalmente fora, e quem segura o resto é o prompt.
- **Experimento: reescrever a pergunta com o LLM antes de buscar. Resultado neutro, fica desligado.** A diferença foi de uma pergunta em 24 (ruído) e o modelo às vezes troca o tema da pergunta (ex.: "consentimento" virou "notificação de vazamento"). Mantive o código atrás da flag `USE_REWRITE`, com o eval que documenta o resultado.
- **Dockerfile fora do escopo:** a imagem com torch tem vários GB e o Ollama depende da GPU do host.

## Limitações conhecidas

- Avaliação pequena (24 perguntas), com gabarito escrito por mim e prompts ajustados olhando essas mesmas perguntas: os números são otimistas.
- A qualidade da resposta final (citações corretas, recusas em perguntas vizinhas como GDPR) ainda não é medida automaticamente.
- Perguntas com erro de digitação ou muito vagas ainda falham (ex.: "concentimento"), e "prazo para o controlador responder" não encontra o artigo esperado (hipótese: diferença de vocabulário entre a pergunta e o texto da lei, a investigar).
- Cada pergunta é independente: não há memória de conversa.

## Próximos passos

- Avaliação ponta a ponta das respostas (citações corretas, recusas).
- Busca híbrida (palavras-chave + vetor) e reranking local, já que o Hit@4 está bem acima do Hit@1.
- Mais perguntas e um conjunto de validação separado.

## Stack

Python · pypdf · sentence-transformers (`bge-m3`) · ChromaDB · Ollama (Qwen2.5 7B) · Streamlit · pytest · GitHub Actions