"""The web page, the optional password, the shared model lists, and the History list.

  GET  /                the page (web/index.html)
  GET  /api/history     every run of every tab in one list, newest first

Each tab has its own module with its own /api/... routes: r1.py (R1), rflow.py (R2), jewel.py (Jewellery), imggen.py (Image).
The model lists below (TEXT_MODELS, SIZES, EFFORTS) are shared by all of them.

Optional password: set APP_PASSWORD in .env and the browser asks for it (user name can be anything).
"""
import base64
import os
import secrets
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware

import main as core

router = APIRouter()

# What the tabs offer. To add a size or text model, add it here.
SIZES = {
    "1024x1024": "Square 1:1 (1024x1024)",
    "1088x1360": "Feed 4:5 (1088x1360)",
    "1024x1536": "Portrait 2:3 (1024x1536)",
    "1536x1024": "Landscape 3:2 (1536x1024)",
}

# Text models and the reasoning-effort values each one accepts (from OpenAI's model pages).
TEXT_MODELS = {
    "gpt-6.1-sol": {"slug": "sol", "label": "Sol: balanced",
                    "efforts": ["low", "medium", "high", "xhigh", "max"]},
    "gpt-6-astra": {"slug": "astra", "label": "Astra: most capable, costs more",
                    "efforts": ["low", "medium", "high", "xhigh", "max"]},
    "gpt-6-luna": {"slug": "luna", "label": "Luna: cheapest",
                   "efforts": ["none", "low", "medium", "high", "xhigh", "max"]},
    # Google: thinking_level low | medium (default) | high.  Needs GEMINI_API_KEY.
    "gemini-4-argon": {"slug": "argon", "provider": "google", "label": "Gemini 4 Argon (Google): latest flagship",
                       "efforts": ["low", "medium", "high"]},
    "gemini-3.8-flash": {"slug": "flash", "provider": "google", "label": "Gemini 3.8 Flash (Google): fast, low price",
                         "efforts": ["low", "medium", "high"]},
    # Meta Model API: reasoning effort minimal..max ("none" is refused).  Needs MODEL_API_KEY.
    "muse-spark-1.3": {"slug": "spark", "provider": "meta", "label": "Muse Spark 1.3 (Meta): fast, low price",
                       "efforts": ["minimal", "low", "medium", "high", "xhigh", "max"]},
    "muse-wonder-1.0": {"slug": "wonder", "provider": "meta", "label": "Muse Wonder 1.0 (Meta): most capable, costs more",
                        "efforts": ["minimal", "low", "medium", "high", "xhigh", "max"]},
}
TEXT_PROVIDER = {k: v.get("provider", "openai") for k, v in TEXT_MODELS.items()}
EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]

# ---------------------------------------------------------------- password (optional)
class PasswordMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        pw = os.getenv("APP_PASSWORD", "")
        if not pw or request.url.path == "/health":
            return await call_next(request)
        header = request.headers.get("authorization", "")
        if header.lower().startswith("basic "):
            try:
                given = base64.b64decode(header[6:]).decode("utf-8", "ignore").partition(":")[2]
            except Exception:
                given = ""
            if secrets.compare_digest(given.encode(), pw.encode()):
                return await call_next(request)
        return Response("Password required", status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="Image compare"'})


# ---------------------------------------------------------------- page + History
@router.get("/", response_class=HTMLResponse)
def page():
    return (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")


def _text_ready(model: str) -> bool:
    p = TEXT_PROVIDER[model]
    return core.gemini_ready() if p == "google" else core.meta_ready() if p == "meta" else True


@router.get("/api/history")
def history():
    """Every run in one list, newest first."""
    import imggen
    import jewel
    import r1
    import rflow
    rows = []
    rows.extend(r1.r1_list())
    rows.extend(rflow.list_rows())
    rows.extend(jewel.list_rows())
    rows.extend(imggen.list_rows())
    import editorial
    rows.extend(editorial.list_rows())
    import aimodel
    rows.extend(aimodel.list_rows())
    rows.sort(key=lambda r: -r["ts"])
    return {"runs": rows}
