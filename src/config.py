import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "data" / "lgpd.pdf"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "lgpd"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "2000"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.0"))
USE_REWRITE = os.getenv("USE_REWRITE", "false").lower() == "true"