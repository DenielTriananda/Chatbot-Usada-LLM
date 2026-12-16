"""Retrieval dengan LangChain. Pembagian peran:

    ChromaDB (langchain_chroma.Chroma) = DATABASE vektor: menyimpan embedding, teks paragraf, dan metadata.
    FAISS    (langchain_community FAISS) = MESIN PENCARIAN: index vektor (+ id & nama dokumen untuk filter), tanpa teks.

    pertanyaan ── embedding ONNX ─────────┬─ FAISS: cari 25 id paragraf termirip (inner product = cosine)
                                          └─ BM25Retriever: cari 25 id paragraf berdasarkan kata kunci (Indonesia + Bali)
               ── digabung Reciprocal Rank Fusion (rantai LCEL RunnableParallel → RunnableLambda)
               ── top-k id ── Chroma.get(ids) ── teks & metadata paragraf dari ChromaDB

Embedding: LazarusNLP/all-indo-e5-small-v4 lewat ONNX Runtime int8 (OnnxEmbeddings, default, tanpa PyTorch) atau
HuggingFaceEmbeddings (EMBED_PROVIDER=huggingface). Modelnya sama dengan notebook, jadi vektor di ChromaDB tetap dipakai.
Index FAISS dibangun dari embedding yang sudah tersimpan di ChromaDB (tanpa embed ulang).
"""
from __future__ import annotations

import csv
import re
import threading
from dataclasses import dataclass, field

import chromadb
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda, RunnableParallel

from . import config

PIPELINE = "FAISS (pencarian) + ChromaDB (data) + BM25"

STOPWORDS = set("""
yang dan di ke dari untuk dengan pada adalah itu ini juga atau dalam tidak akan oleh sebagai karena
agar bila jika maka lalu kemudian ada apa bagaimana berapa kapan dimana mana siapa mengapa kenapa
saja sudah telah bisa dapat harus seperti tersebut ialah yaitu para pun lah kah nya se beliau hamba
tentang menurut sebutkan jelaskan apakah lontar naskah usada isi
""".split())

# kata umum dalam pertanyaan yang tidak menunjukkan topik (dipakai cek "di luar topik")
GENERIC = set("""
cara membuat buat bikin resep siapa dimana kapan kenapa mengapa bagaimana tolong bisa kamu anda saya aku
informasi info contoh daftar beberapa hari sekarang terbaik paling bagus cepat mudah indonesia dunia tahun berapa
kasih tahu beri berikan cerita ceritakan tentang soal mengenai jelas jelaskan sebut sebutkan arti artinya maksud
pengertian definisi hal halnya yaitu adalah apakah kah dong deh sih ya tidak bukan mana manakah boleh mau ingin
""".split())

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ɏḀ-ỿ]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) > 1 and t not in STOPWORDS]


@dataclass
class Passage:
    id: str
    dokumen: str
    page: int
    folio: str
    halaman_pdf: list[int]
    text: str                       # teks Indonesia (yang di-embed)
    teks_bali: str = ""
    jenis_sumber: str = ""
    sumber_terjemahan: str = ""
    catatan: str = ""

    @property
    def machine_translated(self) -> bool:
        return "mesin" in (self.sumber_terjemahan or "").lower()

    def to_dict(self, full: bool = True) -> dict:
        d = {
            "id": self.id, "dokumen": self.dokumen, "page": self.page, "folio": self.folio,
            "halaman_pdf": self.halaman_pdf, "machine_translated": self.machine_translated,
            "jenis_sumber": self.jenis_sumber,
        }
        if full:
            d.update(text=self.text, teks_bali=self.teks_bali,
                     sumber_terjemahan=self.sumber_terjemahan, catatan=self.catatan)
        else:
            d["snippet"] = self.text[:220] + ("…" if len(self.text) > 220 else "")
        return d


@dataclass
class Hit:
    passage: Passage
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None
    similarity: float | None = None
    extra: dict = field(default_factory=dict)


class LazyHFEmbeddings(Embeddings):
    """HuggingFaceEmbeddings (LangChain) yang baru dimuat saat pertama dipakai, supaya server cepat menyala."""

    def __init__(self):
        self._emb = None
        self._lock = threading.Lock()

    def _get(self) -> Embeddings:
        if self._emb is None:
            with self._lock:
                if self._emb is None:
                    from langchain_huggingface import HuggingFaceEmbeddings
                    kw = {"device": config.EMBED_DEVICE} if config.EMBED_DEVICE else {}
                    q = {"normalize_embeddings": True}
                    if config.QUERY_PREFIX:
                        q["prompt"] = config.QUERY_PREFIX
                    self._emb = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL, model_kwargs=kw,
                                                      encode_kwargs={"normalize_embeddings": True},
                                                      query_encode_kwargs=q)
        return self._emb

    def embed_query(self, text: str) -> list[float]:
        return self._get().embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._get().embed_documents(texts)


class OnnxEmbeddings(Embeddings):
    """LazarusNLP/all-indo-e5-small-v4 lewat ONNX Runtime (int8), tanpa PyTorch / sentence-transformers.
    Meniru sentence-transformers: tokenizer XLM-R (maks. 512 token) → model → mean pooling (pakai attention mask)
    → normalisasi. Karena modelnya sama, vektor lama di vectordb/ dan faiss_index/ tetap dipakai."""

    BATCH = 16

    def __init__(self):
        self._sess = None
        self._lock = threading.Lock()

    def _load(self):
        if self._sess is None:
            with self._lock:
                if self._sess is None:
                    import onnxruntime as ort
                    from tokenizers import Tokenizer
                    d = config.ONNX_DIR
                    model = next((p for p in [d / "model_int8.onnx", d / "model.onnx"] if p.exists()), None)
                    if model is None or not (d / "tokenizer.json").exists():
                        raise RuntimeError(f"Model ONNX tidak ada di {d}. Jalankan: cd data_embedding && python buat_model_onnx.py")
                    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
                    tok.enable_truncation(max_length=config.ONNX_MAX_LEN)
                    pad = tok.token_to_id("<pad>")
                    tok.enable_padding(pad_id=1 if pad is None else pad, pad_token="<pad>")
                    so = ort.SessionOptions()
                    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
                    self._inputs = {i.name for i in sess.get_inputs()}
                    self._outputs = [o.name for o in sess.get_outputs()]
                    self._tok, self._sess = tok, sess
        return self._sess

    def _encode(self, texts: list[str]) -> list[list[float]]:
        import numpy as np
        sess = self._load()
        out: list[list[float]] = []
        for s in range(0, len(texts), self.BATCH):
            enc = self._tok.encode_batch(texts[s:s + self.BATCH])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            res = dict(zip(self._outputs, sess.run(None, feed)))
            if "sentence_embedding" in res:
                vec = res["sentence_embedding"]
            else:   # last_hidden_state → mean pooling
                h = res.get("last_hidden_state", next(iter(res.values())))
                m = mask[..., None].astype(h.dtype)
                vec = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            vec = vec / np.clip(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12, None)
            out.extend(vec.astype(float).tolist())
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._encode([config.QUERY_PREFIX + text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(list(texts))


class Retriever:
    def __init__(self):
        self.embeddings = OnnxEmbeddings() if config.EMBED_PROVIDER == "onnx" else LazyHFEmbeddings()
        if not (config.CHROMA_DIR / "chroma.sqlite3").exists():
            raise RuntimeError(f"Database vektor tidak ditemukan di {config.CHROMA_DIR}. Jalankan notebook embedding terlebih dahulu.")
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.chroma = Chroma(client=client, collection_name=config.COLLECTION_NAME,
                             embedding_function=self.embeddings)
        col = client.get_collection(config.COLLECTION_NAME)
        meta = col.metadata or {}
        if meta.get("embedding_model") and meta["embedding_model"] != config.EMBED_MODEL:
            print(f"[PERINGATAN] Koleksi dibuat dengan {meta['embedding_model']}, "
                  f"tetapi EMBED_MODEL={config.EMBED_MODEL}. Hasil pencarian bisa kacau.")
        self.space = self._space(col)

        self.passages: dict[str, Passage] = {}
        self.by_doc: dict[str, list[str]] = {}
        self._load_passages()
        self._build_bm25()
        self.faiss = self._load_or_build_faiss()

        # rantai LCEL: dua retriever paralel, lalu digabung RRF
        self.chain = RunnableParallel(vector=RunnableLambda(self._vector_hits),
                                      bm25=RunnableLambda(self._bm25_hits)) | RunnableLambda(self._fuse)

    # ---------- data ----------
    @staticmethod
    def _space(col) -> str:
        try:
            cfg = col.configuration_json or {}
            return ((cfg.get("hnsw") or {}).get("space") or (col.metadata or {}).get("hnsw:space") or "l2").lower()
        except Exception:
            return (col.metadata or {}).get("hnsw:space", "l2")

    def _sim_chroma(self, d: float) -> float:
        # embedding ternormalisasi: l2 (kuadrat) = 2 - 2·cos  →  cos = 1 - d/2
        return 1 - d / 2 if self.space == "l2" else 1 - d

    def _load_passages(self):
        got = self.chroma.get(include=["documents", "metadatas"])
        extra = {}
        if config.PEMERIKSAAN_CSV.exists():
            with open(config.PEMERIKSAAN_CSV, encoding="utf-8-sig", newline="") as f:
                extra = {r["id"]: r for r in csv.DictReader(f)}
        else:
            print(f"[INFO] {config.PEMERIKSAAN_CSV} tidak ada: teks Bali tidak dipakai.")

        for pid, doc, m in zip(got["ids"], got["documents"], got["metadatas"]):
            e = extra.get(pid, {})
            hal = m.get("halaman_pdf") or []
            if isinstance(hal, (int, float)):
                hal = [int(hal)]
            elif isinstance(hal, str):
                hal = [int(x) for x in re.findall(r"\d+", hal)]
            self.passages[pid] = Passage(
                id=pid, dokumen=m["dokumen"], page=int(m["page"]), folio=str(m.get("folio") or ""),
                halaman_pdf=list(hal), text=doc,
                teks_bali=e.get("teks_bali", ""), jenis_sumber=e.get("jenis_sumber", ""),
                sumber_terjemahan=e.get("sumber_terjemahan", ""), catatan=e.get("catatan", ""),
            )
        for p in sorted(self.passages.values(), key=lambda p: (p.dokumen, p.page)):
            self.by_doc.setdefault(p.dokumen, []).append(p.id)

    def _build_bm25(self):
        # teks Indonesia + teks Bali: istilah Bali (nama tanaman, penyakit, mantra) tetap bisa dicari
        docs = [Document(page_content=p.text + " " + p.teks_bali, metadata={"id": p.id, "dokumen": p.dokumen})
                for p in self.passages.values()]
        self.bm25 = BM25Retriever.from_documents(docs, preprocess_func=tokenize, k=config.CANDIDATES)
        self.vocab = {t for d in docs for t in tokenize(d.page_content)}   # semua kata yang ada di korpus

    def _load_or_build_faiss(self) -> FAISS | None:
        """FAISS dimuat dari folder FAISS_DIR; bila belum ada (atau jumlahnya beda), dibangun dari embedding ChromaDB."""
        d = config.FAISS_DIR
        try:
            if (d / "index.faiss").exists():
                fs = FAISS.load_local(str(d), self.embeddings, allow_dangerous_deserialization=True,
                                      distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)
                if fs.index.ntotal == len(self.passages):
                    return fs
                print("[INFO] Index FAISS tidak cocok dengan ChromaDB, dibangun ulang.")
            got = self.chroma.get(include=["embeddings", "metadatas"])
            # FAISS hanya index pencarian: simpan vektor + id & dokumen (untuk filter). Teks tetap di ChromaDB.
            fs = FAISS.from_embeddings(
                text_embeddings=[("", list(map(float, e))) for e in got["embeddings"]],
                embedding=self.embeddings,
                metadatas=[{"id": i, "dokumen": m["dokumen"]} for i, m in zip(got["ids"], got["metadatas"])],
                ids=got["ids"], distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)
            d.mkdir(parents=True, exist_ok=True)
            fs.save_local(str(d))
            print(f"[OK] Index FAISS dibangun dari ChromaDB ({fs.index.ntotal} vektor) → {d}")
            return fs
        except Exception as e:
            print(f"[PERINGATAN] FAISS tidak tersedia ({type(e).__name__}: {e}). Hanya ChromaDB yang dipakai.")
            return None

    def on_topic(self, query: str) -> tuple[bool, list[str]]:
        """Apakah pertanyaan menyinggung isi korpus? True bila minimal OFFTOPIC_RATIO (default separuh) dari
        kata khasnya muncul di teks lontar (Indonesia/Bali). Kata umum pertanyaan ("bagaimana", "cara", ...) tidak dihitung.
        Diuji: 0/27 pertanyaan relevan ditolak, 9/12 pertanyaan luar topik ditolak (sisanya ditangani aturan prompt)."""
        words = [w for w in tokenize(query) if w not in GENERIC and len(w) >= 3]
        if not words or config.OFFTOPIC_RATIO <= 0:   # hanya kata umum (mis. "apa saja?"): biarkan LLM menilai
            return True, []
        found = [w for w in words if w in self.vocab or (w.endswith("nya") and w[:-3] in self.vocab)]
        ok = bool(found) and len(found) / len(words) >= config.OFFTOPIC_RATIO
        return ok, [w for w in words if w not in found]

    # ---------- embedding ----------
    def warmup(self):
        self.embeddings.embed_query("tes")

    # ---------- pencarian ----------
    def _vector_hits(self, q: dict) -> list[tuple[str, float]]:
        """Pencarian makna di FAISS: hasilnya hanya id paragraf + skor kemiripan."""
        try:
            return self._vector_search(q)
        except Exception as e:   # mis. model ONNX belum ada: tetap jawab dengan hasil BM25
            print(f"[PERINGATAN] Pencarian makna gagal ({type(e).__name__}: {str(e)[:160]}). Hanya BM25 yang dipakai.")
            return []

    def _vector_search(self, q: dict) -> list[tuple[str, float]]:
        n, allowed = q["n"], q["allowed"]
        if self.faiss is not None:
            flt = (lambda md: md.get("dokumen") in allowed) if allowed else None
            res = self.faiss.similarity_search_with_score(q["query"], k=n, filter=flt,
                                                         fetch_k=max(200, n * 8) if allowed else n)
            return [(doc.metadata["id"], float(score)) for doc, score in res]   # inner product = cosine
        # cadangan bila FAISS tidak bisa dibuat: cari langsung di ChromaDB
        where = None
        if allowed:
            al = sorted(allowed)
            where = {"dokumen": al[0]} if len(al) == 1 else {"dokumen": {"$in": al}}
        res = self.chroma.similarity_search_with_score(q["query"], k=n, filter=where)
        return [(doc.id, self._sim_chroma(float(dist))) for doc, dist in res]

    def _bm25_hits(self, q: dict) -> list[str]:
        if not config.HYBRID:
            return []
        toks = tokenize(q["query"])
        if not toks:
            return []
        scores = self.bm25.vectorizer.get_scores(toks)        # skor BM25 dari BM25Retriever LangChain
        out = []
        for i in sorted(range(len(scores)), key=lambda j: -scores[j]):
            if scores[i] <= 0 or len(out) >= q["n"]:
                break
            md = self.bm25.docs[i].metadata
            if not q["allowed"] or md["dokumen"] in q["allowed"]:
                out.append(md["id"])
        return out

    def _fuse(self, r: dict) -> list[dict]:
        """Reciprocal Rank Fusion atas id paragraf dari FAISS dan BM25."""
        fused: dict[str, dict] = {}
        for rank, (pid, sim) in enumerate(r["vector"]):
            f = fused.setdefault(pid, {"id": pid, "score": 0.0})
            f["score"] += 1 / (config.RRF_K + rank + 1)
            f["vector_rank"], f["similarity"] = rank + 1, round(sim, 4)
        for rank, pid in enumerate(r["bm25"]):
            f = fused.setdefault(pid, {"id": pid, "score": 0.0})
            f["score"] += 1 / (config.RRF_K + rank + 1)
            f["bm25_rank"] = rank + 1
        return sorted(fused.values(), key=lambda f: -f["score"])

    def _from_chroma(self, ids: list[str]) -> dict[str, Passage]:
        """Ambil teks & metadata paragraf dari ChromaDB (database) berdasarkan id hasil pencarian."""
        if not ids:
            return {}
        got = self.chroma.get(ids=ids, include=["documents", "metadatas"])
        out = {}
        for pid, doc, m in zip(got["ids"], got["documents"], got["metadatas"]):
            base = self.passages.get(pid)           # teks Bali & info terjemahan dari pemeriksaan.csv
            out[pid] = Passage(
                id=pid, dokumen=m["dokumen"], page=int(m["page"]), folio=str(m.get("folio") or ""),
                halaman_pdf=base.halaman_pdf if base else [], text=doc,
                teks_bali=base.teks_bali if base else "", jenis_sumber=base.jenis_sumber if base else "",
                sumber_terjemahan=base.sumber_terjemahan if base else "", catatan=base.catatan if base else "")
        return out

    def search(self, query: str, k: int | None = None, dokumen: list[str] | None = None) -> list[Hit]:
        k = k or config.TOP_K
        allowed = {d for d in (dokumen or []) if d in self.by_doc} or None
        ranked = self.chain.invoke({"query": query, "n": max(config.CANDIDATES, k), "allowed": allowed})[:k]
        data = self._from_chroma([f["id"] for f in ranked])
        return [Hit(data[f["id"]], f["score"], f.get("vector_rank"), f.get("bm25_rank"), f.get("similarity"))
                for f in ranked if f["id"] in data]

    # ---------- akses dokumen ----------
    def neighbors(self, pid: str) -> tuple[str | None, str | None, int]:
        p = self.passages[pid]
        ids = self.by_doc[p.dokumen]
        i = ids.index(pid)
        return (ids[i - 1] if i > 0 else None, ids[i + 1] if i + 1 < len(ids) else None, len(ids))

    def documents(self) -> list[dict]:
        out = []
        for name, ids in self.by_doc.items():
            ps = [self.passages[i] for i in ids]
            out.append({
                "dokumen": name, "jumlah_page": len(ids),
                "terjemahan_mesin": sum(p.machine_translated for p in ps),
                "hanya_teks_asli": all(p.jenis_sumber == "teks_asli_lontar" for p in ps),
                "pdf": (config.PDF_DIR / f"{name}.pdf").exists(),
            })
        return out
