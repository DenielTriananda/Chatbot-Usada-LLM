# Usada AI: Chatbot RAG Lontar Usada Bali

Chatbot tanya-jawab untuk korpus lontar Usada Bali (30 lontar, 1.449 paragraf). Langkah ini melanjutkan
`preprocessing_usada_bali.ipynb` dan `embedding_vectordb_usada_bali.ipynb`.

Tampilannya mengikuti gaya ruang obrolan Claude. Setiap jawaban memberi sitasi `[1] [2]` yang bisa diklik,
lalu membuka panel di kanan yang langsung menampilkan **PDF asli lontar** (folder `Dataset/`) di halaman tempat paragraf
itu berada, dengan tombol paragraf sebelumnya/berikutnya dan tombol buka di tab baru.

## Cara memasang

1. Folder ini (`llm_website`) harus sejajar dengan `data_embedding`, yang berisi `Dataset/`, `output/`, dan `vectordb/`
   hasil notebook. Website mencari data di sana secara otomatis.
   ```
   Project/
   ├─ data_embedding/   ← Dataset, notebook, output, vectordb
   └─ llm_website/      ← folder ini
   ```
2. Pasang paket:
   ```bash
   pip install -r requirements.txt
   ```
3. Atur LLM: salin `.env.example` menjadi `.env`, lalu buka tanda `#` pada **satu** penyedia dan isi API key-nya.
   Yang paling mudah dan gratis: **Gemini** (aistudio.google.com/apikey) atau **Groq** (console.groq.com, pakai `openai/gpt-oss-120b` dengan `LLM_REASONING_EFFORT=low`; `llama-3.3-70b-versatile` sudah dihentikan).
   Untuk offline, pakai **Ollama** (`ollama pull qwen2.5:7b`).
   Nama model berubah dari waktu ke waktu, jadi cek nama terbaru di dokumentasi penyedianya.
   > Tanpa `.env`, chatbot tetap jalan dalam **mode kutipan**: menampilkan paragraf paling relevan tanpa dirangkum LLM.
4. Jalankan:
   ```bash
   python run.py
   ```
   lalu buka **http://localhost:8000**.

> **Embedding**: model LazarusNLP/all-indo-e5-small-v4 (sama dengan notebook) dijalankan dengan ONNX Runtime dalam format int8,
> tanpa PyTorch. Data `vectordb/` + `faiss_index/` dari notebook dipakai langsung. Buat modelnya **sekali saja**:
> `cd ../data_embedding && pip install onnx huggingface_hub && python buat_model_onnx.py` (mengunduh ±470 MB, menghasilkan
> `model_onnx/model_int8.onnx` ±120 MB, lalu mengecek kemiripan vektornya dengan vektor asli). Alternatif lewat
> sentence-transformers/PyTorch: `EMBED_PROVIDER=huggingface` dan `pip install -r requirements-huggingface.txt`.

## Halaman Tanaman & bahan obat

Halaman ini **menjelaskan dan menyebutkan** tanaman/bahan dalam lontar, tanpa menyebut penyakit apa yang diobati.
Datanya sudah jadi di `data/bahan.json` (tidak perlu menjalankan apa pun): 346 bahan, 293 di antaranya tanaman.

Isi tiap tanaman:
- **Penjelasan singkat**: jenis, berapa kali dan di berapa lontar disebut, tulisan di lontar (nama Bali/Kawi, mis. *kasuna* →
  bawang putih, *isen* → lengkuas, *jangu/dringo* → jeringau), bagian yang paling sering disebut, cara pakai umum, bahan pendamping.
- **Sifat menurut lontar** (191 tumbuhan): golongan panas / sejuk / sedang untuk tiap bagian (daging kayu, daun, kulit batang,
  akar, getah…), diambil dari lontar *Taru Pramana* dan *Usada Taru Premana* yang ditulis sebagai tumbuhan berbicara.
- **Disebut dalam**: daftar lontar & lembar yang menyebut tanaman itu; klik lembar untuk membuka paragraf sumber dan PDF aslinya.

Data disusun otomatis dari teks terjemahan dengan kamus bahan dan pola kalimat (pada sampel uji: nama bahan presisi 86%,
recall 88%), jadi selalu cek paragraf sumbernya.

## Pustaka lontar (PDF asli)
Halaman **Pustaka lontar** membaca langsung PDF asli dari folder `../data_embedding/Dataset/` (boleh bersubfolder), bukan dari
dataset hasil preprocessing. Lokasinya bisa diubah lewat `ASLI_PDF_DIR` di `.env`. Nama file PDF harus tetap sama dengan saat preprocessing,
karena nama itu dipakai untuk mencocokkan sitasi chatbot ke halaman PDF aslinya.

## Cara kerja (LangChain)

Pembagian peran:

| Komponen | Peran | Isi |
|---|---|---|
| **ChromaDB** (`langchain_chroma.Chroma`, folder `vectordb/`) | **Database vektor** | embedding, teks paragraf, metadata (dokumen, folio, halaman) |
| **FAISS** (`langchain_community` FAISS, folder `faiss_index/`) | **Mesin pencarian makna** | index `IndexFlatIP` + id paragraf (dan dokumen untuk filter), tanpa teks |
| **BM25Retriever** (LangChain) | Pencarian kata kunci | teks Indonesia + Bali |

```
Pertanyaan
  ├─ salam?               → dijawab langsung
  ├─ di luar topik?       → ditolak tanpa LLM (kata khas tidak ada di korpus)
  ├─ pertanyaan lanjutan? → condense chain: ChatPromptTemplate | ChatOpenAI | StrOutputParser
  └─ Retrieval (rantai LCEL RunnableParallel → RunnableLambda):
        ├─ OnnxEmbeddings (LazarusNLP, ONNX int8) → FAISS: 25 id paragraf termirip (inner product = cosine)
        └─ BM25Retriever:              25 id paragraf berdasarkan kata kunci
      → Reciprocal Rank Fusion → 6 id teratas → Chroma.get(ids): teks & metadata dari ChromaDB
  → answer chain: ChatPromptTemplate(system + riwayat + SUMBER [1]..[6]) | ChatOpenAI (streaming) | StrOutputParser
  → website mengubah [n] menjadi chip yang membuka PDF asli di halaman sumbernya
```

- Index FAISS dibangun dari embedding yang sudah tersimpan di ChromaDB (tanpa embed ulang), di notebook embedding atau
  otomatis saat website pertama dijalankan bila folder `faiss_index/` belum ada.
- **Mengapa hybrid?** Embedding kurang peka pada istilah Bali yang jarang (nama tanaman/penyakit seperti *dapdap*, *loloh*,
  *tiwang*, *cetik*). BM25 menangkap kecocokan kata persisnya, juga dari teks Bali (mis. *boreh*, *isen*, *akah*).
- **ChatOpenAI** dipakai untuk semua API yang kompatibel OpenAI: Groq, Gemini, OpenRouter, OpenAI, Ollama.

## Fitur
| Fitur | Keterangan |
|---|---|
| Streaming jawaban | Token muncul langsung; bisa dihentikan (tombol ■) |
| Sitasi + panel sumber | Chip `[n]` dengan tooltip, kartu sumber, panel PDF asli di halaman yang tepat |
| Pertanyaan di luar topik | Ditolak tanpa memanggil LLM bila kurang dari separuh kata khasnya ada di korpus (`OFFTOPIC_RATIO`); salam dijawab dengan contoh pertanyaan. Jawaban tanpa sitasi tidak menampilkan kartu "Sumber" |
| Langkah pencarian | "Membaca 6 paragraf dari 3 lontar" bisa dibuka: kueri hasil tulis ulang, skor kemiripan, peringkat BM25 |
| Filter lontar | Batasi pencarian ke lontar tertentu (tombol "Semua lontar" di kotak input) |
| Tanaman & bahan obat | Penjelasan tiap tanaman/bahan: nama di lontar, sifat panas/sejuk/sedang, bagian & cara pakai, lontar yang menyebutnya (tanpa nama penyakit) |
| Pustaka lontar | Daftar 30 PDF asli dari folder `Dataset/` (judul, tahun, halaman, ukuran). Klik untuk membuka PDF; ada lompat ke halaman, buka di tab baru, unduh |
| Riwayat percakapan | Tersimpan di browser (localStorage), bisa dihapus |
| Salin, buat ulang, 👍/👎 | Umpan balik disimpan di `logs/feedback.jsonl` untuk evaluasi |
| Tanda terjemahan mesin | 274 paragraf hasil Google Translate diberi badge dan peringatan |
| Mode gelap | Otomatis mengikuti sistem, bisa diganti manual |

## API
| Endpoint | Fungsi |
|---|---|
| `POST /api/chat` | `{messages:[{role,content}], dokumen?:[...], top_k?}` → SSE: `sources`, `token`, `done`, `error` |
| `GET /api/search?q=...&k=10` | Uji retrieval tanpa LLM |
| `GET /api/passage/{id}` | Detail paragraf + id sebelum/sesudah + URL PDF |
| `GET /api/documents`, `GET /api/document/{nama}` | Daftar lontar / isi satu lontar |
| `GET /api/pustaka` | Daftar PDF asli (judul, tahun, jumlah halaman, ukuran) |
| `GET /asli/{file}.pdf#page=N` | PDF asli lontar |
| `GET /pdf/{nama}.pdf#page=N` | PDF hasil korpus (cadangan bila PDF asli tidak ada) |
| `GET /api/bahan`, `GET /api/bahan/{key}` | Daftar tanaman & bahan / detail (sifat, lontar & lembar yang menyebut) |
| `POST /api/feedback` | Simpan 👍/👎 |

Dokumentasi interaktif: http://localhost:8000/docs

## Pengaturan penting (`.env`)
- `TOP_K` (6): jumlah paragraf yang dikirim ke LLM. Naikkan untuk pertanyaan luas.
- `HYBRID` (true): matikan untuk membandingkan vektor saja vs hybrid (bagus untuk bab evaluasi laporan).
- `CONDENSE_QUESTION` (true): tulis ulang pertanyaan lanjutan. Matikan bila LLM lambat/terbatas kuota.
- `EMBED_PROVIDER` (onnx): `onnx` = model ONNX int8 di `../data_embedding/model_onnx/`; `huggingface` = sentence-transformers (PyTorch). Keduanya memakai `vectordb/` + `faiss_index/`.

## Struktur kode
- `app/config.py`: membaca `.env`
- `app/rag.py`: LangChain: OnnxEmbeddings (Embeddings LangChain di atas ONNX Runtime) / HuggingFaceEmbeddings, FAISS (pencarian), Chroma (database), BM25Retriever, rantai LCEL retrieval hybrid
- `app/llm.py`: LangChain: ChatPromptTemplate + ChatOpenAI + StrOutputParser (jawaban streaming & tulis ulang pertanyaan), mode kutipan
- `app/explore.py`: memuat data tanaman & bahan dari `data/` untuk API
- `app/main.py`: server FastAPI
- `static/`: UI (HTML/CSS/JS murni, tanpa build). `marked` dan `DOMPurify` disertakan di `static/vendor/`

## Saran pengembangan berikutnya
1. **Reranker** (mis. `BAAI/bge-reranker-v2-m3`): urutkan ulang 25 kandidat sebelum diambil 6 teratas. Biasanya ini peningkatan akurasi paling besar untuk RAG.
2. **Evaluasi terukur**: buat 30–50 pasangan pertanyaan + paragraf jawaban, lalu ukur Hit@k / MRR (vektor vs hybrid vs reranker) dan faithfulness jawaban (mis. dengan RAGAS). Data 👍/👎 di `logs/feedback.jsonl` bisa jadi bahan tambahan.
3. **Glosarium istilah Bali**: daftar nama tanaman/penyakit (Bali → Indonesia → nama latin) untuk memperluas kueri, misalnya pencarian "kunyit" ikut mencari padanan Bali-nya.
4. **Jawaban dalam Bahasa Bali**: tambahkan opsi bahasa jawaban, karena teks Bali sudah tersedia.
5. **Verifikasi terjemahan mesin**: halaman admin untuk memperbaiki 274 paragraf terjemahan Google, lalu embed ulang hanya paragraf tersebut.
6. **Deploy**: Hugging Face Spaces / Render (CPU cukup), dengan kuota per pengguna jika memakai API berbayar.

> Catatan: isi lontar adalah warisan budaya dan pengetahuan tradisional, bukan saran medis. System prompt
> sudah menginstruksikan model untuk mengingatkan hal ini saat pengguna menanyakan pengobatan untuk dirinya.
