"""Jalankan chatbot:  python run.py   lalu buka http://localhost:8000"""
import os

import uvicorn

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"\n  Usada AI berjalan di  http://localhost:{port}\n")
    uvicorn.run("app.main:app", host=os.getenv("HOST", "127.0.0.1"), port=port, reload=False)
