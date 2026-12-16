# Deploy Usada AI ke Vercel (gratis, paket Hobby)

Embedding memakai model **LazarusNLP/all-indo-e5-small-v4** (sama dengan notebook) dalam format **ONNX int8**, dijalankan dengan
ONNX Runtime tanpa PyTorch. Data `vectordb/` (ChromaDB) dan `faiss_index/` (FAISS) dari notebook dipakai langsung, tanpa
embedding ulang dan tanpa kunci API embedding.

Supaya bundel **di bawah 500 MB** (batas Vercel untuk Python):
- file model int8 (±120 MB) tidak ikut dibundel, tetapi di-host di Hugging Face dan diunduh ke `/tmp` setiap kali instance baru
  menyala (beberapa detik);
- library bawaan chromadb/langchain yang tidak pernah dipakai website dihapus saat build (±130 MB).

Perkiraan bundel ±470 MB (library ±400 MB + tokenizer 17 MB + data ±30 MB).

| File | Fungsi |
|---|---|
| `vercel_app.py` | Entrypoint Vercel. Mengunduh model ke `/tmp`, menyalin ChromaDB ke `/tmp` (sistem file Vercel hanya-baca), meneruskan PDF dari repo GitHub, lalu memuat `llm_website/app/main.py` |
| `vercel_build.py` | Dijalankan saat build: mengunduh tokenizer, menghapus library tak terpakai, mencatat daftar PDF (`pdf_manifest.json`) |
| `pyproject.toml` | Daftar library untuk Vercel (sama dengan `llm_website/requirements.txt`) |
| `vercel.json` | Batas waktu 300 dtk, file yang ikut dibundel |
| `.vercelignore`, `.gitignore` | File yang tidak di-upload (`.env`, notebook, `model_onnx/`) |
| `.python-version` | Python 3.12 |

## 1. Buat dan cek model ONNX (di laptop, sekali saja)

```bat
cd data_embedding
pip install onnx onnxruntime tokenizers huggingface_hub chromadb
python buat_model_onnx.py
```
Script ini mengunduh `onnx/model.onnx` (±470 MB) dari Hugging Face, mengecilkannya ke int8, lalu membandingkan vektornya dengan
vektor asli di `vectordb/`. Hasilnya harus **AMAN** (kemiripan cosine rata-rata ≥ 0,97). File hasilnya:
`data_embedding/model_onnx/model_int8.onnx`.

Coba website di laptop: `cd ..\llm_website`, `pip install -r requirements.txt`, `python run.py`.

## 2. Upload model ke Hugging Face (gratis)

1. Daftar di huggingface.co → **New Model** → nama misalnya `usada-onnx` → pilih **Private**
   (halaman model aslinya tidak mencantumkan lisensi, jadi lebih aman tidak dibagikan publik).
2. **Files → Add file → Upload files** → pilih `model_int8.onnx` → Commit.
3. Buat token baca: **Settings → Access Tokens → Create new token** (tipe *Read*).
4. URL modelnya: `https://huggingface.co/USERNAME/usada-onnx/resolve/main/model_int8.onnx`

## 3. Upload proyek ke GitHub

Pastikan 30 PDF asli ada di `data_embedding/Dataset/`, lalu dari folder `Project`:
```bat
git init
git add .
git commit -m "Usada AI"
git branch -M main
git remote add origin https://github.com/USERNAME/usada-ai.git
git push -u origin main
```
`.gitignore` sudah mencegah `.env` (kunci API) dan `model_onnx/` (terlalu besar untuk GitHub) ikut ter-upload. Repo boleh Private.

## 4. Import di Vercel (lewat web)

1. vercel.com → login dengan GitHub → **Add New → Project** → pilih repo `usada-ai`.
2. Framework Preset biarkan otomatis, Root Directory `./`.
3. **Environment Variables**:

   | Nama | Nilai |
   |---|---|
   | `ONNX_MODEL_URL` | URL dari langkah 2 |
   | `ONNX_MODEL_TOKEN` | token Hugging Face (*Read*) |
   | `LLM_BASE_URL` | `https://api.groq.com/openai/v1` |
   | `LLM_API_KEY` | kunci Groq |
   | `LLM_MODEL` | `openai/gpt-oss-120b` |
   | `LLM_REASONING_EFFORT` | `low` |
   | `VERCEL_ANALYZE_BUILD_OUTPUT` | `1` (opsional: log build menampilkan ukuran bundel) |

4. **Deploy**. Setelah selesai, buka URL `https://usada-ai-xxxx.vercel.app`.

Setiap `git push` berikutnya akan otomatis di-deploy ulang. Cara CLI juga bisa: `npm i -g vercel`, `vercel`, `vercel --prod`.

## Yang perlu diketahui

- **Ukuran**: ±470 MB itu perkiraan dari pengukuran library ditambah data, cukup dekat dengan batas 500 MB. Angka pastinya
  terlihat di log build (dengan `VERCEL_ANALYZE_BUILD_OUTPUT=1`). Kalau build gagal dengan pesan
  *exceeds the maximum uncompressed size*, tambahkan `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` (fitur beta sampai 5 GB) lalu Redeploy.
- **Tanpa `ONNX_MODEL_URL`**, model dibuat saat build dan ikut dibundel (±620 MB, butuh `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`).
- **Cold start**: setelah lama tidak dipakai, permintaan pertama butuh beberapa detik lebih lama (mengunduh model, memuat
  ChromaDB, FAISS, BM25). Buka website sekali sebelum demo.
- **Kuota Groq gratis** (30 permintaan/menit, 1.000/hari) dipakai bersama semua pengunjung. Embedding tidak berkuota karena
  dihitung di server.
- **Umpan balik 👍/👎** disimpan di `/tmp` dan hilang saat instance mati (Vercel tidak punya disk permanen).
- **PDF** tidak ikut bundel. Saat dibuka, `vercel_app.py` mengambilnya dari repo GitHub yang di-deploy
  (`raw.githubusercontent.com`) dan meneruskannya ke browser secara streaming (tidak terkena batas respons 4,5 MB), termasuk
  permintaan per bagian (Range) sehingga `#page=N` langsung bekerja. Repo **publik** tidak perlu pengaturan apa pun;
  repo **privat** perlu `GITHUB_TOKEN` (fine-grained token, izin *Contents: Read-only* untuk repo ini).
