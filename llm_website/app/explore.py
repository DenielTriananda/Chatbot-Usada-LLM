"""Data Tanaman & Bahan Obat (dibaca dari data/bahan.json)."""
from __future__ import annotations

import json

from . import config


class Explorer:
    def __init__(self):
        self.reload()

    def reload(self):
        f = config.DATA_DIR / "bahan.json"
        data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        self.bahan = {b["key"]: b for b in data}

    @property
    def ready(self) -> bool:
        return bool(self.bahan)

    def stats(self) -> dict:
        return {"ready": self.ready, "bahan": len(self.bahan),
                "tanaman": sum(b["jenis"] == "tanaman" for b in self.bahan.values()),
                "bersifat": sum(1 for b in self.bahan.values() if b.get("sifat")),
                "paragraf": len({p for b in self.bahan.values() for p in b["sebutan"]})}

    def list_bahan(self) -> list[dict]:
        f = ["key", "nama", "jenis", "alias", "jumlah_sebutan", "jumlah_lontar", "bagian", "sifat"]
        return [{k: b[k] for k in f if k in b} for b in self.bahan.values()]

    def detail(self, key: str, passages: dict) -> dict | None:
        b = self.bahan.get(key)
        if not b:
            return None
        sebutan = []
        for pid in b["sebutan"]:
            p = passages.get(pid)
            if p:
                sebutan.append({"id": pid, "dokumen": p.dokumen, "folio": p.folio, "page": p.page,
                                "machine_translated": p.machine_translated})
        return {**b, "sebutan": sebutan}

