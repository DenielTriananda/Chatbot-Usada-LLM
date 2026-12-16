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


import traceback  # noqa: E402

_errors: list[str] = []   # kesalahan saat menyala; ditampilkan di /api/vercel-status (dan di halaman bila aplikasi gagal)


def _try(step: str, fn):
    try:
        return fn()
    except Exception:
        print(f"[GAGAL] {step}:\n{traceback.format_exc()}")
        _errors.append(f"{step}:\n{traceback.format_exc()[-2500:]}")
        return None


def _copy_chroma() -> Path:
    # ChromaDB (database vektor) → /tmp agar bisa dibuka (SQLite butuh akses tulis)
    dst = TMP / "vectordb"
    if not dst.exists():
        shutil.copytree(DATA / "vectordb", dst)
    return dst


chroma_tmp = _try("Salin ChromaDB ke /tmp", _copy_chroma) or DATA / "vectordb"
onnx_dir = _try("Unduh model ONNX (ONNX_MODEL_URL / ONNX_MODEL_TOKEN)", _download_model)
pdf_stub = _try("Daftar PDF (pdf_manifest.json)", _pdf_stub)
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


def _pdf_source() -> tuple[str | None, dict]:
    """Alamat asal file PDF. Default: repo GitHub yang di-deploy (raw.githubusercontent.com), dari variabel sistem Vercel.
    Repo privat: isi GITHUB_TOKEN (token read-only). Bisa juga PDF_SOURCE_URL = alamat folder data_embedding lain."""
    base = os.getenv("PDF_SOURCE_URL", "").strip().rstrip("/")
    if not base:
        owner, repo = os.getenv("VERCEL_GIT_REPO_OWNER"), os.getenv("VERCEL_GIT_REPO_SLUG")
        ref = os.getenv("VERCEL_GIT_COMMIT_SHA") or os.getenv("VERCEL_GIT_COMMIT_REF") or "main"
        if owner and repo:
            base = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/data_embedding"
    headers = {}
    tok = os.getenv("GITHUB_TOKEN", "").strip() or os.getenv("PDF_SOURCE_TOKEN", "").strip()
    if tok:
        headers["Authorization"] = ("Bearer " if "huggingface" in base else "token ") + tok
    return base or None, headers


def _pdf_proxy(fastapi_app):
    """Ganti route /asli/... dan /pdf/... milik aplikasi: file diambil dari sumber di atas lalu di-stream ke browser
    (respons streaming tidak terkena batas 4,5 MB Vercel). Header Range diteruskan supaya PDF besar bisa dibuka
    per bagian dan #page=N langsung bekerja."""
    from urllib.parse import quote

    import httpx
    from fastapi import HTTPException, Request
    from fastapi.responses import StreamingResponse
    from starlette.background import BackgroundTask

    base, auth = _pdf_source()
    fastapi_app.router.routes[:] = [r for r in fastapi_app.router.routes
                                    if getattr(r, "path", "") not in ("/asli/{rel:path}", "/pdf/{name}")]

    async def stream(url: str, name: str, request: Request):
        if not base:
            raise HTTPException(404, "Sumber PDF belum diatur (PDF_SOURCE_URL).")
        headers = dict(auth)
        if request.headers.get("range"):
            headers["Range"] = request.headers["range"]
        # klien baru per permintaan: aman walau runtime memakai event loop berbeda untuk tiap permintaan
        client = httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(60, connect=15))
        r = await client.send(client.build_request("GET", url, headers=headers), stream=True)

        async def close():
            await r.aclose()
            await client.aclose()

        if r.status_code >= 400:
            await close()
            raise HTTPException(404 if r.status_code in (401, 403, 404) else 502,
                                f"PDF tidak bisa diambil dari sumber (HTTP {r.status_code}). "
                                "Repo GitHub privat? Isi GITHUB_TOKEN di Vercel.")
        out = {"Content-Type": "application/pdf", "Accept-Ranges": "bytes",
               "Content-Disposition": f"inline; filename*=UTF-8''{quote(name)}",
               "Cache-Control": "public, max-age=86400"}
        for h in ("content-length", "content-range"):
            if h in r.headers:
                out[h] = r.headers[h]
        return StreamingResponse(r.aiter_bytes(1 << 16), status_code=r.status_code, headers=out,
                                 background=BackgroundTask(close))

    @fastapi_app.get("/asli/{rel:path}")
    async def asli(rel: str, request: Request):
        if ".." in rel.split("/") or not rel.lower().endswith(".pdf"):
            raise HTTPException(404, "PDF tidak ditemukan")
        return await stream(f"{base}/Dataset/{quote(rel)}", rel.rsplit("/", 1)[-1], request)

    @fastapi_app.get("/pdf/{name}")
    async def pdf(name: str, request: Request):
        if "/" in name or not name.lower().endswith(".pdf"):
            raise HTTPException(404, "PDF tidak ditemukan")
        return await stream(f"{base}/output/05_pdf_per_dokumen/{quote(name)}", name, request)


def _load_app():
    from app import main  # aplikasi FastAPI asli

    # PDF tidak ada di dalam fungsi (terlalu besar). Daftar PDF diambil dari manifest, dan file PDF-nya
    # diteruskan (streaming) dari GitHub / PDF_SOURCE_URL oleh route /asli dan /pdf di bawah.
    if (DATA / "pdf_manifest.json").exists() and not any((DATA / "Dataset").rglob("*.pdf")):
        import json
        _asli = json.loads((DATA / "pdf_manifest.json").read_text(encoding="utf-8"))["asli"]
        main.pustaka_items = lambda: _asli
        _pdf_proxy(main.app)

    # Jalankan inisialisasi sekarang (sekali per instance), lalu kosongkan hook startup agar tidak dobel.
    if main.retriever is None:
        main._startup()
        try:
            main.app.router.on_startup.clear()
        except AttributeError:
            pass

    @main.app.get("/api/vercel-status")
    def vercel_status():
        return {"ok": not _errors, "errors": _errors, "onnx_dir": os.environ.get("ONNX_DIR"),
                "pdf_source": _pdf_source()[0], "pdf_token": bool(_pdf_source()[1]),
                "model_ada": Path(os.environ.get("ONNX_DIR", "")).joinpath("model_int8.onnx").exists()}

    return main.app


def _error_app():
    """Bila aplikasi gagal dimuat, tampilkan penyebabnya (bukan hanya 500 FUNCTION_INVOCATION_FAILED)."""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    import html
    err = FastAPI()

    @err.get("/{path:path}", response_class=HTMLResponse)
    def show(path: str = ""):
        body = "\n\n".join(html.escape(e) for e in _errors)
        return HTMLResponse(f"<h2>Usada AI gagal dimuat di Vercel</h2><p>Kirim teks di bawah ini untuk diperbaiki.</p>"
                            f"<pre style='white-space:pre-wrap'>{body}</pre>", status_code=500)
    return err


app = _try("Memuat aplikasi (llm_website/app)", _load_app) or _error_app()
