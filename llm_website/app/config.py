"""Konfigurasi aplikasi. Semua nilai bisa diubah lewat file .env (lihat .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _path(key: str, default: str) -> Path:
    p = Path(os.getenv(key, default))
    return p if p.is_absolute() else (ROOT / p).resolve()


def _bool(key: str, default: bool) -> bool:
    return os.getenv(key, str(default)).strip().lower() in {"1", "true", "yes", "ya"}


# --- data hasil notebook (folder data_embedding, sejajar dengan folder chatbot ini) ---
DATA_FOLDER = os.getenv("DATA_FOLDER", "data_embedding")


def _data_path(key: str, rel: str) -> Path:
    """Cari data hasil notebook. Urutan: nilai di .env, ../data_embedding/<rel>, ./<rel>, ../<rel>.
    Dengan begitu .env lama (mis. CHROMA_DIR=vectordb) tetap berfungsi setelah folder dirapikan."""
    cands = []
    if os.getenv(key):
        p = Path(os.getenv(key))
        cands.append(p if p.is_absolute() else (ROOT / p).resolve())
    cands += [(ROOT.parent / DATA_FOLDER / rel).resolve(), (ROOT.parent / "01_data_embedding" / rel).resolve(),
              (ROOT / rel).resolve(), (ROOT.parent / rel).resolve()]
    return next((c for c in cands if c.exists()), (ROOT.parent / DATA_FOLDER / rel).resolve())


# --- penyedia embedding ---
#   onnx        : LazarusNLP/all-indo-e5-small-v4 versi ONNX int8 lewat ONNX Runtime (default, tanpa PyTorch)
#   huggingface : model yang sama lewat sentence-transformers (butuh PyTorch, pip install -r requirements-huggingface.txt)
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "onnx").strip().lower()

CHROMA_DIR = _data_path("CHROMA_DIR", "vectordb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "usada_bali")
PEMERIKSAAN_CSV = _data_path("PEMERIKSAAN_CSV", "output/02_pemeriksaan/pemeriksaan.csv")
PDF_DIR = _data_path("PDF_DIR", "output/05_pdf_per_dokumen")
ASLI_PDF_DIR = _data_path("ASLI_PDF_DIR", "Dataset")        # PDF asli lontar (sama dengan PDF_DIR di notebook preprocessing)
# Index FAISS (mesin pencarian) dibangun otomatis dari embedding ChromaDB, disimpan di sebelah folder vectordb
FAISS_DIR = _path("FAISS_DIR", str(CHROMA_DIR.parent / "faiss_index"))
DATA_DIR = _path("DATA_DIR", "data")   # data tanaman & bahan obat (sudah jadi, ada di folder chatbot ini)

# --- embedding (HARUS sama dengan notebook embedding) ---
EMBED_MODEL = os.getenv("EMBED_MODEL", "LazarusNLP/all-indo-e5-small-v4")
EMBED_DIM = 384
# model ONNX int8 (dibuat oleh data_embedding/buat_model_onnx.py, atau otomatis saat build di Vercel)
ONNX_DIR = _data_path("ONNX_DIR", "model_onnx")
ONNX_MAX_LEN = int(os.getenv("ONNX_MAX_LEN", "512"))
QUERY_PREFIX = os.getenv("QUERY_PREFIX", "")        # isi "query: " jika memakai intfloat/multilingual-e5-*
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "")        # kosong = otomatis (cuda bila ada)

# --- retrieval ---
TOP_K = int(os.getenv("TOP_K", "6"))                # jumlah sumber yang dikirim ke LLM
CANDIDATES = int(os.getenv("CANDIDATES", "25"))     # kandidat dari tiap retriever sebelum digabung
HYBRID = _bool("HYBRID", True)                      # gabungkan vektor + BM25 (kata kunci)
RRF_K = int(os.getenv("RRF_K", "60"))
# Pertanyaan ditolak (tanpa memanggil LLM) bila kurang dari rasio ini kata khasnya ada di korpus. 0 = matikan.
OFFTOPIC_RATIO = float(os.getenv("OFFTOPIC_RATIO", "0.5"))
# Ingatan percakapan PER ROOM: hanya pesan dari room (percakapan) yang sedang dibuka yang dikirim ke LLM, jadi
# pertanyaan lanjutan dalam room yang sama tetap dipahami, sedangkan room baru mulai tanpa ingatan apa pun.
# Server tidak menyimpan riwayat; setiap permintaan hanya membawa pesan room-nya sendiri dari browser.
CHAT_MEMORY = _bool("CHAT_MEMORY", True)
CONDENSE_QUESTION = _bool("CONDENSE_QUESTION", True)  # tulis ulang pertanyaan lanjutan jadi mandiri (untuk pencarian)

# --- LLM (API yang kompatibel dengan OpenAI: OpenAI, Groq, Gemini, OpenRouter, Ollama, LM Studio) ---
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip() or None
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1200"))
# Untuk model "reasoning" (mis. openai/gpt-oss-120b di Groq): low | medium | high. Kosongkan untuk model biasa.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "").strip()
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "6"))  # jumlah pesan terakhir yang ikut dikirim

# --- lain-lain ---
FEEDBACK_PATH = _path("FEEDBACK_PATH", "logs/feedback.jsonl")
APP_NAME = os.getenv("APP_NAME", "Usada AI")

LLM_ENABLED = bool(LLM_MODEL) and (bool(LLM_API_KEY) or bool(LLM_BASE_URL))


def llm_extra() -> dict:
    """Parameter tambahan untuk API LLM (hanya dikirim bila diisi)."""
    return {"extra_body": {"reasoning_effort": LLM_REASONING_EFFORT}} if LLM_REASONING_EFFORT else {}
