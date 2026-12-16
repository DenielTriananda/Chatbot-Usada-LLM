"""Build command Vercel (dijalankan setelah dependensi terpasang, sebelum deploy).

Embedding: LazarusNLP/all-indo-e5-small-v4 versi ONNX int8, data vectordb/ + faiss_index/ hasil notebook.
  - ONNX_MODEL_URL diisi : model int8 diunduh saat runtime (vercel_app.py), di sini cukup tokenizer → bundel < 500 MB
  - ONNX_MODEL_URL kosong: model diunduh dari Hugging Face, dikuantisasi di sini, lalu ikut dibundel (±620 MB)

Lalu:
1. Menghapus library bawaan chromadb/langchain yang tidak dipakai website, supaya bundel lebih kecil.
   Sudah diuji: website berjalan normal tanpanya.
2. Menyalin PDF ke public/ supaya dilayani CDN Vercel (respons fungsi Vercel dibatasi 4,5 MB).
   URL-nya tetap sama dengan yang dipakai aplikasi: /asli/<file>.pdf dan /pdf/<file>.pdf.
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_embedding"

# library yang terpasang sebagai dependensi chromadb/langchain tetapi tidak pernah di-import website
# (diuji dengan semua endpoint + chat): ±130 MB
UNUSED = ["kubernetes", "sqlalchemy", "hf_xet", "huggingface_hub", "onnx", "uvloop", "httptools", "watchfiles"]


def trim_packages(names):
    import importlib.util
    freed = 0
    for name in names:
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            spec = None
        if not spec or not spec.submodule_search_locations:
            continue
        for loc in spec.submodule_search_locations:
            d = Path(loc)
            if "site-packages" not in str(d) and "_vendor" not in str(d):
                continue          # hanya library pihak ketiga
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            shutil.rmtree(d, ignore_errors=True)
            for extra in d.parent.glob(name + ".libs"):
                shutil.rmtree(extra, ignore_errors=True)
            freed += size
            print(f"[build] hapus {name} ({size / 1e6:.0f} MB) dari {d.parent}")
    print(f"[build] total dihapus: {freed / 1e6:.0f} MB")


def copy_pdfs():
    pairs = [(DATA / "Dataset", ROOT / "public" / "asli"),
             (DATA / "output" / "05_pdf_per_dokumen", ROOT / "public" / "pdf")]
    for src, dst in pairs:
        if not src.is_dir():
            print(f"[build] Lewati (tidak ada): {src}")
            continue
        n = 0
        for f in src.rglob("*.pdf"):
            target = dst / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            n += 1
        print(f"[build] {n} PDF → {dst.relative_to(ROOT)}/")


if __name__ == "__main__":
    if not (DATA / "vectordb" / "chroma.sqlite3").exists():
        sys.exit("[build] data_embedding/vectordb/ tidak ada.")
    sys.path.insert(0, str(DATA))
    import buat_model_onnx
    if os.getenv("ONNX_MODEL_URL", "").strip():
        buat_model_onnx.download_tokenizer()
        print("[build] ONNX_MODEL_URL diisi: model tidak dibundel, diunduh ke /tmp saat website menyala.")
    else:
        buat_model_onnx.build()
    try:
        trim_packages(UNUSED)
    except Exception as e:
        print(f"[build] lewati pemangkasan library: {e}")
    copy_pdfs()
