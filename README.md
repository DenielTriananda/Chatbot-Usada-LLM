# Proyek Usada AI: Chatbot RAG Lontar Usada Bali

```
Project/
├─ data_embedding/          Tahap 1: data & embedding
│  ├─ Dataset/                 30 PDF asli lontar (input)
│  ├─ preprocessing_usada_bali.ipynb
│  ├─ embedding_vectordb_usada_bali.ipynb
│  ├─ output/                  hasil preprocessing (korpus, pemeriksaan, PDF per dokumen)
│  ├─ vectordb/                ChromaDB = database vektor (embedding + teks + metadata)
│  ├─ faiss_index/             FAISS = index pencarian dari embedding yang sama (LangChain)
│  ├─ buat_model_onnx.py       model LazarusNLP versi ONNX int8 untuk website (tanpa PyTorch)
│  └─ model_onnx/              hasil buat_model_onnx.py (tidak di-push ke GitHub)
│
└─ llm_website/             Tahap 2: LLM + website chatbot
   ├─ app/                     backend FastAPI + LangChain (FAISS cari, ChromaDB data, BM25, ChatOpenAI)
   ├─ static/                  tampilan website
   ├─ data/                    data tanaman & bahan obat (sudah jadi)
   ├─ run.py                   menjalankan website
   ├─ requirements.txt
   ├─ .env                     pengaturan LLM (salin dari .env.example)
   └─ README.md                penjelasan lengkap chatbot
```

## Urutan kerja
1. **Tahap 1** (sudah dikerjakan, cukup sekali): di folder `data_embedding`, jalankan `preprocessing_usada_bali.ipynb`,
   lalu `embedding_vectordb_usada_bali.ipynb`. Hasilnya `output/`, `vectordb/` (ChromaDB), dan `faiss_index/` (FAISS).
   Lalu buat model ONNX untuk website: `pip install onnx huggingface_hub` dan `python buat_model_onnx.py`.
2. **Tahap 2**: di folder `llm_website`:
   ```bat
   pip install -r requirements.txt
   copy .env.example .env      (lalu isi API key LLM)
   python run.py
   ```
   Buka http://localhost:8000. Website otomatis membaca data dari `../data_embedding`.

## Deploy online

Lihat `DEPLOY_VERCEL.md` (Vercel, gratis). File `vercel_app.py`, `vercel_build.py`, `pyproject.toml`, `vercel.json` hanya untuk deploy.
