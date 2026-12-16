"""Model embedding LazarusNLP/all-indo-e5-small-v4 versi ONNX int8 (tanpa PyTorch), untuk EMBED_PROVIDER=onnx.

Model yang sama dengan notebook embedding, jadi vektor di vectordb/ dan faiss_index/ TETAP dipakai (tidak embedding ulang).
Langkah:
    1. unduh onnx/model.onnx (470 MB, fp32) + tokenizer.json dari Hugging Face
    2. kuantisasi dinamis ke int8 (±120 MB) dengan onnxruntime  → model_onnx/model_int8.onnx
    3. (laptop) cek: vektor ONNX int8 dibandingkan dengan vektor asli yang tersimpan di ChromaDB

Cara pakai (dari folder data_embedding):
    pip install onnx onnxruntime tokenizers huggingface_hub chromadb numpy
    python buat_model_onnx.py            # buat model + cek kemiripan
    python buat_model_onnx.py --cek      # hanya cek (model sudah ada)

Di Vercel, tokenizer diunduh oleh vercel_build.py dan model int8 diunduh dari ONNX_MODEL_URL (lihat DEPLOY_VERCEL.md).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "LazarusNLP/all-indo-e5-small-v4"
OUT = HERE / "model_onnx"
MODEL_FILE = "model_int8.onnx"
MAX_LEN = 512          # max_seq_length model (sama dengan notebook embedding)


def download_tokenizer(out: Path = OUT) -> Path:
    from huggingface_hub import hf_hub_download
    out.mkdir(parents=True, exist_ok=True)
    for f in ["tokenizer.json", "1_Pooling/config.json"]:
        p = hf_hub_download(REPO, f)
        shutil.copy(p, out / Path(f).name.replace("config.json", "pooling.json"))
    pool = json.loads((out / "pooling.json").read_text())
    if not pool.get("pooling_mode_mean_tokens"):
        sys.exit(f"Pooling model bukan mean pooling: {pool}. OnnxEmbeddings perlu disesuaikan.")
    return out / "tokenizer.json"


def build(out: Path = OUT, keep_fp32: bool = False) -> Path:
    """Unduh model ONNX fp32 lalu kuantisasi ke int8. Hasil: out/model_int8.onnx + tokenizer.json."""
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic

    target = out / MODEL_FILE
    if target.exists():
        print(f"[onnx] Model sudah ada: {target} ({target.stat().st_size / 1e6:.0f} MB)")
        download_tokenizer(out)
        return target
    download_tokenizer(out)
    t0 = time.time()
    print(f"[onnx] Mengunduh {REPO}/onnx/model.onnx (±470 MB) ...")
    fp32 = Path(hf_hub_download(REPO, "onnx/model.onnx"))
    print(f"[onnx] Kuantisasi int8 ...")
    quantize_dynamic(str(fp32), str(target), weight_type=QuantType.QInt8)
    (out / "info.json").write_text(json.dumps({
        "sumber": f"{REPO}/onnx/model.onnx", "kuantisasi": "dynamic int8 (onnxruntime.quantization)",
        "pooling": "mean", "normalisasi": True, "max_seq_length": MAX_LEN, "dimensi": 384}, indent=2))
    if not keep_fp32:
        try:                       # hemat ruang: model fp32 di cache Hugging Face tidak dipakai lagi
            fp32.unlink()
        except OSError:
            pass
    print(f"[onnx] Selesai: {target} ({target.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f} dtk)")
    return target


def cek(n: int = 120):
    """Bandingkan vektor ONNX int8 dengan vektor asli (sentence-transformers) yang tersimpan di ChromaDB."""
    import chromadb
    import numpy as np
    sys.path.insert(0, str(HERE.parent / "llm_website"))
    import os
    os.environ["EMBED_PROVIDER"] = "onnx"
    os.environ.setdefault("ONNX_DIR", str(OUT))
    from app.rag import OnnxEmbeddings

    col = chromadb.PersistentClient(path=str(HERE / "vectordb")).get_collection("usada_bali")
    got = col.get(include=["documents", "embeddings"], limit=n)
    emb = OnnxEmbeddings()
    t0 = time.time()
    mine = np.array(emb.embed_documents(got["documents"]))
    dt = (time.time() - t0) / len(mine)
    ref = np.array(got["embeddings"], dtype=float)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    cos = (mine * ref).sum(1)

    # apakah paragraf terdekatnya tetap sama? (tiap paragraf dicari di antara n paragraf sampel)
    sim_ref, sim_mine = ref @ ref.T, mine @ ref.T
    np.fill_diagonal(sim_ref, -1)
    np.fill_diagonal(sim_mine, -1)
    top_ref = np.argsort(-sim_ref, 1)[:, :5]
    top_mine = np.argsort(-sim_mine, 1)[:, :5]
    overlap = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(top_ref, top_mine)])

    print(f"\nCek {len(mine)} paragraf (ONNX int8 vs vektor asli di ChromaDB):")
    print(f"  kemiripan cosine  rata-rata {cos.mean():.4f} · terendah {cos.min():.4f}")
    print(f"  5 paragraf terdekat yang sama: {overlap * 100:.0f}%")
    print(f"  kecepatan: {dt * 1000:.0f} ms/paragraf di laptop ini")
    if cos.mean() >= 0.97 and cos.min() >= 0.90:
        print("  HASIL: AMAN. Vektor ONNX hampir identik, vectordb/ dan faiss_index/ bisa dipakai tanpa embedding ulang.")
    elif cos.mean() >= 0.90:
        print("  HASIL: CUKUP. Ada sedikit pergeseran; pencarian masih wajar (dibantu BM25).")
    else:
        print("  HASIL: TIDAK COCOK. Ada yang salah (pooling/tokenizer/model). Jangan dipakai.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cek", action="store_true", help="hanya cek kemiripan (model sudah dibuat)")
    ap.add_argument("-n", type=int, default=120, help="jumlah paragraf untuk dicek")
    a = ap.parse_args()
    if not a.cek:
        build()
    cek(a.n)
