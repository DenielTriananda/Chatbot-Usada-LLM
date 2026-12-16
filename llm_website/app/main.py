"""Server FastAPI: API chat (streaming SSE), dokumen sumber, PDF, dan UI."""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, llm
from .explore import Explorer
from .rag import PIPELINE, Retriever

app = FastAPI(title=config.APP_NAME)
STATIC = config.ROOT / "static"
retriever: Retriever | None = None
explorer = Explorer()


@app.on_event("startup")
def _startup():
    global retriever
    retriever = Retriever()
    print(f"[OK] Usada AI · folder: {config.ROOT}")
    print(f"[OK] {len(retriever.passages)} paragraf dari {len(retriever.by_doc)} dokumen dimuat.")
    print(f"[OK] Retrieval (LangChain): " + (PIPELINE if retriever.faiss is not None else "ChromaDB + BM25 (FAISS gagal dibuat)"))
    st = explorer.stats()
    print(f"[OK] Data: {st['tanaman']} tanaman, {st['bahan'] - st['tanaman']} bahan lain ({st['bersifat']} dengan keterangan sifat)"
          if st["ready"] else f"[PERINGATAN] Data tanaman tidak ditemukan di {config.DATA_DIR}")
    print(f"[OK] LLM: {config.LLM_MODEL if config.LLM_ENABLED else 'belum dikonfigurasi (mode kutipan)'}")
    # muat model embedding di latar belakang supaya pertanyaan pertama tidak lama
    threading.Thread(target=_warmup, daemon=True).start()


def _warmup():
    if config.LLM_ENABLED:
        err = llm.check()
        print(f"[GAGAL] LLM: {err}" if err else f"[OK] LLM tersambung: {config.LLM_MODEL}")
    try:
        retriever.warmup()
        print(f"[OK] Model embedding siap: {config.EMBED_MODEL}")
    except Exception as e:
        print("[GAGAL] Memuat model embedding:", e)


# ---------------- schema ----------------
class Msg(BaseModel):
    role: str
    content: str


class ChatReq(BaseModel):
    messages: list[Msg] = Field(min_length=1)
    dokumen: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=15)


class FeedbackReq(BaseModel):
    rating: int                       # 1 = suka, -1 = tidak suka
    question: str = ""
    answer: str = ""
    sources: list[str] = []
    comment: str = ""


# ---------------- API ----------------
@app.get("/api/info")
def info():
    return {
        "app": config.APP_NAME, "llm_enabled": config.LLM_ENABLED,
        "llm_model": config.LLM_MODEL or None, "embed_model": config.EMBED_MODEL,
        "hybrid": config.HYBRID, "top_k": config.TOP_K,
        "pipeline": PIPELINE if retriever.faiss is not None else "ChromaDB + BM25",
        "jumlah_page": len(retriever.passages), "documents": retriever.documents(),
        "indeks": explorer.stats(),
    }


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
def chat(req: ChatReq):
    msgs = [m.model_dump() for m in req.messages]
    question = msgs[-1]["content"].strip()
    # ingatan per room: browser hanya mengirim pesan dari room yang sedang dibuka (room baru = riwayat kosong);
    # server tidak menyimpan apa pun di antara permintaan
    history = msgs[:-1] if config.CHAT_MEMORY else []
    if not question:
        raise HTTPException(400, "Pertanyaan kosong")

    def gen():
        t0 = time.time()
        try:
            if llm.is_greeting(question) and not history:
                yield _sse("sources", {"query": question, "sources": []})
                yield _sse("token", {"t": llm.GREETING_REPLY})
                yield _sse("done", {"ms": int((time.time() - t0) * 1000)})
                return
            if llm.tugas_luar(question):      # ada tugas di luar isi lontar: langsung ditolak, LLM tidak dipanggil
                yield _sse("sources", {"query": question, "sources": []})
                yield _sse("token", {"t": llm.TUGAS_LUAR_REPLY})
                yield _sse("done", {"ms": int((time.time() - t0) * 1000)})
                return
            query = llm.condense(history, question)
            ok, asing = retriever.on_topic(query)
            if not ok:                      # di luar isi lontar: jawab tetap, LLM tidak dipanggil
                yield _sse("sources", {"query": query, "sources": []})
                yield _sse("token", {"t": llm.off_topic_reply(asing)})
                yield _sse("done", {"ms": int((time.time() - t0) * 1000)})
                return
            hits = retriever.search(query, k=req.top_k, dokumen=req.dokumen)
            yield _sse("sources", {
                "query": query, "pipeline": PIPELINE,
                "sources": [{**h.passage.to_dict(full=False), "n": n, "score": round(h.score, 5),
                             "similarity": h.similarity, "vector_rank": h.vector_rank,
                             "bm25_rank": h.bm25_rank}
                            for n, h in enumerate(hits, 1)],
            })
            if config.LLM_ENABLED:
                tokens = llm.stream_answer(history, question, hits)
            else:
                tokens = llm.extractive_answer(hits)
            for tok in tokens:
                yield _sse("token", {"t": tok})
            yield _sse("done", {"ms": int((time.time() - t0) * 1000)})
        except Exception as e:
            yield _sse("error", {"message": llm.explain_error(e) or f"{type(e).__name__}: {e}"})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/search")
def search(q: str, k: int = 10, dokumen: str | None = None):
    """Pencarian langsung tanpa LLM (berguna untuk menguji retrieval)."""
    docs = [d for d in (dokumen or "").split("|") if d] or None
    return [{**h.passage.to_dict(full=False), "score": round(h.score, 5), "similarity": h.similarity,
             "vector_rank": h.vector_rank, "bm25_rank": h.bm25_rank}
            for h in retriever.search(q, k=k, dokumen=docs)]


# ---------- PDF asli lontar (folder Dataset) ----------
_asli_cache: dict = {"key": None, "items": []}


def _pdf_pages(path) -> int | None:
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def pustaka_items() -> list[dict]:
    root = config.ASLI_PDF_DIR
    if not root.is_dir():
        return []
    files = sorted(root.rglob("*.pdf"), key=lambda p: p.name.lower())
    key = tuple((str(f), f.stat().st_mtime) for f in files)
    if _asli_cache["key"] != key:            # hitung jumlah halaman sekali, ulang bila isi folder berubah
        items = []
        for f in files:
            m = re.search(r"\s*-?\s*(\d{4})$", f.stem)
            items.append({"nama": f.stem, "judul": f.stem[:m.start()].strip() if m else f.stem,
                          "tahun": int(m.group(1)) if m else None, "halaman": _pdf_pages(f),
                          "ukuran_kb": round(f.stat().st_size / 1024),
                          "url": "/asli/" + quote(f.relative_to(root).as_posix())})
        _asli_cache.update(key=key, items=items)
    return _asli_cache["items"]


def asli_url(dokumen: str) -> str | None:
    return next((x["url"] for x in pustaka_items() if x["nama"] == dokumen), None)


@app.get("/api/pustaka")
def pustaka():
    return {"folder": str(config.ASLI_PDF_DIR), "ada": config.ASLI_PDF_DIR.is_dir(), "items": pustaka_items()}


@app.get("/asli/{rel:path}")
def asli_pdf(rel: str):
    root = config.ASLI_PDF_DIR.resolve()
    path = (root / rel).resolve()
    if root not in path.parents or path.suffix.lower() != ".pdf" or not path.exists():
        raise HTTPException(404, "PDF tidak ditemukan")
    return FileResponse(path, media_type="application/pdf",
                        headers={"Content-Disposition": f"inline; filename*=UTF-8''{quote(path.name)}"})


@app.get("/api/passage/{pid}")
def passage(pid: str):
    p = retriever.passages.get(pid)
    if not p:
        raise HTTPException(404, "Paragraf tidak ditemukan")
    prev_id, next_id, total = retriever.neighbors(pid)
    pdf = (config.PDF_DIR / f"{p.dokumen}.pdf").exists()
    asli = asli_url(p.dokumen)
    hal = p.halaman_pdf[0] if p.halaman_pdf else 1
    return {**p.to_dict(), "prev_id": prev_id, "next_id": next_id, "total": total,
            "asli_url": f"{asli}#page={hal}" if asli else None,
            "pdf_url": f"/pdf/{quote(p.dokumen)}.pdf#page={p.page}" if pdf else None}


@app.get("/api/documents")
def documents():
    return retriever.documents()


@app.get("/api/document/{name}")
def document(name: str):
    ids = retriever.by_doc.get(name)
    if not ids:
        raise HTTPException(404, "Dokumen tidak ditemukan")
    return {"dokumen": name, "passages": [retriever.passages[i].to_dict(full=False) for i in ids]}


# ---------- Tanaman & Bahan Obat ----------
@app.get("/api/bahan")
def list_bahan():
    return explorer.list_bahan()


@app.get("/api/bahan/{key}")
def get_bahan(key: str):
    d = explorer.detail(key, retriever.passages)
    if not d:
        raise HTTPException(404, "Bahan tidak ditemukan")
    return d


@app.post("/api/feedback")
def feedback(req: FeedbackReq):
    config.FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.FEEDBACK_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"waktu": datetime.now().isoformat(timespec="seconds"), **req.model_dump()},
                           ensure_ascii=False) + "\n")
    return {"ok": True}


@app.get("/pdf/{name}")
def pdf(name: str):
    path = (config.PDF_DIR / name).resolve()
    if path.parent != config.PDF_DIR.resolve() or path.suffix.lower() != ".pdf" or not path.exists():
        raise HTTPException(404, "PDF tidak ditemukan")
    # inline -> dibuka di browser (iframe/tab baru), bukan diunduh
    return FileResponse(path, media_type="application/pdf",
                        headers={"Content-Disposition": f"inline; filename*=UTF-8''{quote(path.name)}"})


APP_VERSION = "2026.12.13-panel-pdf"
NO_CACHE = {"Cache-Control": "no-cache, no-store, must-revalidate"}


@app.middleware("http")
async def _no_cache_static(request, call_next):
    # browser selalu cek ulang file UI, jadi perubahan langsung terlihat tanpa Ctrl+F5
    resp = await call_next(request)
    if request.url.path.startswith("/static/"):
        resp.headers.update(NO_CACHE)
    return resp


@app.get("/")
def index():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for f in ("style.css", "app.js"):          # ?v=<waktu ubah file> agar cache lama tidak terpakai
        v = int((STATIC / f).stat().st_mtime)
        html = html.replace(f'/static/{f}"', f'/static/{f}?v={v}"')
    return HTMLResponse(html, headers=NO_CACHE)


app.mount("/static", StaticFiles(directory=STATIC), name="static")
