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