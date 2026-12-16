"""Entrypoint Vercel untuk Usada AI.

Hanya menyiapkan lingkungan serverless Vercel, lalu memuat aplikasi asli di llm_website/:
- sistem file Vercel read-only (kecuali /tmp)  → ChromaDB disalin ke /tmp karena SQLite-nya perlu bisa ditulis
- embedding: LazarusNLP/all-indo-e5-small-v4 versi ONNX int8 (tanpa PyTorch), data vectordb/ + faiss_index/ hasil notebook.
  Model dari ONNX_MODEL_URL diunduh ke /tmp saat instance menyala (bundel < 500 MB), atau dibuat saat build bila URL kosong.
- inisialisasi (memuat ChromaDB, FAISS, BM25) dijalankan sekali saat instance baru menyala
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "llm_website"
DATA = ROOT / "data_embedding"
TMP = Path("/tmp/usada")
TMP.mkdir(parents=True, exist_ok=True)


# ChromaDB (database vektor) → /tmp agar bisa dibuka (SQLite butuh akses tulis)
chroma_tmp = TMP / "vectordb"
if not chroma_tmp.exists():
    shutil.copytree(DATA / "vectordb", chroma_tmp)


def _download_model() -> Path | None:
    """Dengan ONNX_MODEL_URL: model int8 (±120 MB) tidak ikut bundel, diunduh ke /tmp saat
    instance baru menyala, supaya bundel tetap di bawah 500 MB. ONNX_MODEL_TOKEN untuk repo Hugging Face privat."""
    url = os.getenv("ONNX_MODEL_URL", "").strip()
    bundled = DATA / "model_onnx"
    if not url or (bundled / "model_int8.onnx").exists():
        return None
    d = TMP / "model_onnx"
    target = d / "model_int8.onnx"
    if not target.exists():
        import time
        import urllib.request
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(bundled / "tokenizer.json", d / "tokenizer.json")
        from urllib.parse import urlsplit

        class _Redirect(urllib.request.HTTPRedirectHandler):
            # Hugging Face mengalihkan file besar ke CDN lain (URL bertanda tangan). Token tidak boleh ikut
            # dikirim ke host lain: selain bocor, CDN bisa menolak permintaan yang membawa dua cara autentikasi.
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                new = super().redirect_request(req, fp, code, msg, headers, newurl)
                if new is not None and urlsplit(newurl).netloc != urlsplit(req.full_url).netloc:
                    new.remove_header("Authorization")
                return new

        req = urllib.request.Request(url, headers={"User-Agent": "usada-ai"})
        if os.getenv("ONNX_MODEL_TOKEN"):
            req.add_header("Authorization", "Bearer " + os.environ["ONNX_MODEL_TOKEN"].strip())
        t0, part = time.time(), target.with_suffix(".part")
        opener = urllib.request.build_opener(_Redirect)
        with opener.open(req, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if part.stat().st_size < 1_000_000:
            raise RuntimeError(f"File dari ONNX_MODEL_URL terlalu kecil ({part.stat().st_size} byte). Cek URL/token.")
        part.rename(target)
        print(f"[OK] Model ONNX diunduh ({target.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.1f} dtk)")
    return d


def _pdf_stub() -> Path | None:
    """PDF dilayani CDN dari public/, tidak ada di dalam fungsi. Aplikasi hanya perlu tahu file <dokumen>.pdf ADA,
    jadi dibuat file kosong bernama sama di /tmp (isi PDF-nya tetap diambil dari CDN)."""
    mf = DATA / "pdf_manifest.json"
    if not mf.exists():
        return None
    import json
    d = TMP / "pdf_per_dokumen"
    d.mkdir(parents=True, exist_ok=True)
    for name in json.loads(mf.read_text(encoding="utf-8"))["per_dokumen"]:
        (d / name).touch()
    return d


onnx_dir = _download_model()
pdf_stub = _pdf_stub()
for k, v in {
    "EMBED_PROVIDER": "onnx",
    "CHROMA_DIR": str(chroma_tmp),
    "FAISS_DIR": str(DATA / "faiss_index"),     # index FAISS hanya dibaca
    "ONNX_DIR": str(onnx_dir or DATA / "model_onnx"),
    "PEMERIKSAAN_CSV": str(DATA / "output" / "02_pemeriksaan" / "pemeriksaan.csv"),
    "PDF_DIR": str(pdf_stub or DATA / "output" / "05_pdf_per_dokumen"),
    "ASLI_PDF_DIR": str(DATA / "Dataset"),
    "FEEDBACK_PATH": str(TMP / "feedback.jsonl"),
    "ANONYMIZED_TELEMETRY": "False",
}.items():
    os.environ.setdefault(k, v)

sys.path.insert(0, str(WEB))
from app import main  # noqa: E402  (aplikasi FastAPI asli)

# Daftar PDF asli untuk halaman Pustaka & tautan sumber diambil dari manifest (PDF-nya sendiri ada di CDN)
if (DATA / "pdf_manifest.json").exists() and not any((DATA / "Dataset").rglob("*.pdf")):
    import json
    _asli = json.loads((DATA / "pdf_manifest.json").read_text(encoding="utf-8"))["asli"]
    main.pustaka_items = lambda: _asli

# Jalankan inisialisasi sekarang (sekali per instance), lalu kosongkan hook startup agar tidak dobel.
if main.retriever is None:
    main._startup()
    try:
        main.app.router.on_startup.clear()
    except AttributeError:
        pass

app = main.app
