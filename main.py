import base64
import os
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from openai import OpenAI, OpenAIError

from costing import MAI_MODELS, META_MODELS, NANO_MODELS, NANO_SIZE_FOR_QUALITY, USD_TO_INR, _as_dict, compute_cost, log_cost, total_so_far

load_dotenv()
os.environ["TZ"] = "Asia/Kolkata"          # every timestamp (runs, History, cost log) is in Indian Standard Time
if hasattr(time, "tzset"):
    time.tzset()
COST_LOG = str(Path(__file__).parent / "cost_log.csv")
OUTPUT_DIR = Path(__file__).parent / "outputs"  # one numbered sub-folder per request

MAX_UPLOAD_MB = 10
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/webp"}

app = FastAPI(title="Image Generation Backend")
client = OpenAI()  # reads OPENAI_API_KEY from the environment

OUTPUT_DIR.mkdir(exist_ok=True)
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")  # open saved images in the browser


def safe_name(name: str) -> str:
    """A file-name-safe version of an uploaded photo's name (without the extension)."""
    return re.sub(r"[^A-Za-z0-9._\-]+", "_", Path(name or "image").stem)[:40] or "image"


def _check_size(size: str) -> None:
    """Catch invalid sizes before spending an API call (rules for the 2.5 models)."""
    if size == "auto":
        return
    try:
        w, h = (int(x) for x in size.lower().split("x"))
    except ValueError:
        raise HTTPException(400, "size must be 'auto' or WIDTHxHEIGHT, e.g. 1024x1024.")
    if w % 16 or h % 16:
        raise HTTPException(400, "Width and height must be multiples of 16.")
    if max(w, h) > 3840 or not (655_360 <= w * h <= 8_294_400):
        raise HTTPException(400, "Size out of range (max edge 3840, 655,360 to 8,294,400 pixels).")
    if max(w, h) / min(w, h) > 3:
        raise HTTPException(400, "Aspect ratio can be at most 3:1.")


async def _read_image(file: UploadFile) -> tuple[str, bytes, str]:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(400, "Upload a PNG, JPEG or WEBP image.")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image must be under {MAX_UPLOAD_MB} MB.")
    return (file.filename or "input.png", data, file.content_type)


_NANO_RATIOS = [(1, 1), (2, 3), (3, 2), (3, 4), (4, 3), (4, 5), (5, 4), (9, 16), (16, 9), (21, 9)]
_gemini = None
_gemini_lock = threading.Lock()
try:                                   # load Google's library once at start-up: importing it from several
    from google import genai as _genai  # worker threads at the same time gives a "circular import" error
except Exception:                      # not installed yet: only Nano Banana is unavailable
    _genai = None


def gemini_ready() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def _gemini_client():
    global _gemini
    with _gemini_lock:
        if _gemini is None:
            if not gemini_ready():
                raise HTTPException(400, "Nano Banana needs GEMINI_API_KEY in the server's .env file.")
            if _genai is None:
                raise HTTPException(500, "Google's library is not installed: run pip install -r requirements.txt on the server and restart.")
            _gemini = _genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        return _gemini


def _aspect_for(size: str) -> str:
    """'1088x1360' -> '4:5' (the nearest ratio Nano Banana supports)."""
    w, h = (int(x) for x in size.lower().split("x"))
    a, b = min(_NANO_RATIOS, key=lambda r: abs(r[0] / r[1] - w / h))
    return f"{a}:{b}"


def _generate_nano(image, prompt: str, size: str, model: str, quality: str):
    """Nano Banana (Google) edit: input photo + prompt -> image bytes. quality low/medium/high -> 1K/2K/4K."""
    cfg = {}
    if os.getenv("NANO_THINKING"):                     # optional: minimal | medium | high
        cfg["generation_config"] = {"thinking_level": os.getenv("NANO_THINKING")}
    photos = image if isinstance(image, list) else [image]      # one photo, or several sent together
    try:
        it = _gemini_client().interactions.create(
            model=model,
            input=[{"type": "text", "text": prompt}]
                  + [{"type": "image", "data": base64.b64encode(im[1]).decode("ascii"), "mime_type": im[2] or "image/png"} for im in photos],
            response_format={"type": "image", "aspect_ratio": _aspect_for(size),
                             "image_size": NANO_SIZE_FOR_QUALITY.get(quality, "2K")},
            **cfg,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"Google error: {e}")
    data = getattr(getattr(it, "output_image", None), "data", None)
    if not data:
        why = (getattr(it, "output_text", None) or "").strip()[:200]
        raise HTTPException(502, "Google returned no image" + (f": {why}" if why else "."))
    u = getattr(it, "usage", None)
    usage = {"input_tokens": int(getattr(u, "total_input_tokens", 0) or 0),
             # thinking tokens are billed at the output rate
             "output_tokens": int(getattr(u, "total_output_tokens", 0) or 0) + int(getattr(u, "total_thought_tokens", 0) or 0)}
    return base64.b64decode(data), usage


_meta = None
_meta_lock = threading.Lock()


def meta_ready() -> bool:
    return bool(os.getenv("MODEL_API_KEY"))


def _meta_client():
    global _meta
    with _meta_lock:
        if _meta is None:
            if not meta_ready():
                raise HTTPException(400, "Muse Image needs MODEL_API_KEY in the server's .env file.")
            _meta = OpenAI(base_url=os.getenv("META_API_BASE", "https://api.meta.ai/v1"),
                           api_key=os.getenv("MODEL_API_KEY"), timeout=240)   # Meta's API speaks the OpenAI format
        return _meta


def _generate_muse(image, prompt: str, size: str, model: str, quality: str):
    """Meta Muse Image edit: input photo + prompt -> image bytes. Flat price, no quality levels."""
    c = _meta_client()
    base = dict(model=model, prompt=prompt, image=image, n=1, output_format="png")
    try:
        try:
            result = c.images.edit(size=size, **base)         # size only sets the aspect ratio for Muse
        except OpenAIError as e:
            if "size" not in str(e).lower():
                raise
            result = c.images.edit(**base)                    # this endpoint refused size: retry without it
    except OpenAIError as e:
        raise HTTPException(502, f"Meta error: {e}")
    item = result.data[0] if result.data else None
    b64 = getattr(item, "b64_json", None)
    if not b64:
        raise HTTPException(502, "Meta returned no image data.")
    return base64.b64decode(b64), None


def _find_b64(obj):
    """The longest base64-looking string anywhere in a JSON reply (the API's exact field name is not relied on)."""
    best = ""
    if isinstance(obj, str):
        return obj if len(obj) > 1000 else ""
    if isinstance(obj, dict):
        for k in ("b64_json", "image", "data"):               # the likely names first
            if k in obj:
                f = _find_b64(obj[k])
                if f:
                    return f
        for v in obj.values():
            f = _find_b64(v)
            if len(f) > len(best):
                best = f
    elif isinstance(obj, list):
        for v in obj:
            f = _find_b64(v)
            if len(f) > len(best):
                best = f
    return best


def _generate_mai(image, prompt: str, size: str, model: str, quality: str):
    """Microsoft MAI Image on Microsoft Foundry: edit (photo(s) + prompt -> image). Needs MAI_ENDPOINT and MAI_API_KEY in .env.
    The deployment name defaults to the model name; override with MAI_DEPLOYMENT_<MODEL> (e.g. MAI_DEPLOYMENT_MAI_IMAGE_2_7_FLASH)."""
    import httpx
    endpoint, key = (os.getenv("MAI_ENDPOINT") or "").rstrip("/"), os.getenv("MAI_API_KEY")
    if not endpoint or not key:
        raise HTTPException(400, "Microsoft MAI needs MAI_ENDPOINT and MAI_API_KEY in the server's .env file.")
    deployment = os.getenv("MAI_DEPLOYMENT_" + re.sub(r"[^A-Za-z0-9]+", "_", model).upper()) or model
    w, h = (int(x) for x in size.lower().split("x"))
    photos = image if isinstance(image, list) else [image]
    if len(photos) > 5:
        raise HTTPException(400, "Microsoft MAI takes at most 5 photos per image.")
    files = [("image", (im[0] or "photo.png", im[1], im[2] or "image/png")) for im in photos]   # repeated field "image"
    try:
        r = httpx.post(f"{endpoint}/mai/v1/images/edits", headers={"api-key": key}, timeout=300,
                       data={"model": deployment, "prompt": prompt, "width": str(w), "height": str(h)}, files=files)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Microsoft error: {e}")
    if r.status_code >= 300:
        raise HTTPException(502, f"Microsoft error {r.status_code}: {r.text[:300]}")
    try:
        b64 = _find_b64(r.json())
    except ValueError:
        b64 = ""
    if not b64:
        raise HTTPException(502, "Microsoft returned no image data.")
    return base64.b64decode(b64), None


def generate_text(provider: str, model: str, effort: str, instructions: str, user_text: str, image):
    """One text-model call that reads photo(s). provider: openai | google | meta.
    `image` is one (name, bytes, content-type) tuple or a list of them. user_text is sent as written.
    Returns (reply text, usage dict {"input_tokens", "output_tokens"}); output includes hidden thinking tokens."""
    images = image if isinstance(image, list) else [image]
    parts = [(base64.b64encode(im[1]).decode("ascii"), im[2] or "image/png") for im in images]
    if provider == "google":
        try:
            it = _gemini_client().interactions.create(
                model=model,
                input=[{"type": "text", "text": f"{instructions}\n\n{user_text}"}]
                      + [{"type": "image", "data": b64, "mime_type": mime} for b64, mime in parts],
                generation_config={"thinking_level": effort},
            )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(502, f"Google error: {e}")
        u = getattr(it, "usage", None)
        usage = {"input_tokens": int(getattr(u, "total_input_tokens", 0) or 0),
                 "output_tokens": int(getattr(u, "total_output_tokens", 0) or 0) + int(getattr(u, "total_thought_tokens", 0) or 0)}
        return (getattr(it, "output_text", None) or ""), usage
    pics = [{"type": "input_image", "image_url": f"data:{mime};base64,{b64}"} for b64, mime in parts]
    if provider == "meta":
        c = _meta_client()
        msg = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": user_text}] + pics}]
        try:
            try:
                resp = c.responses.create(model=model, instructions=instructions, reasoning={"effort": effort}, input=msg)
            except OpenAIError as e:
                if "instruction" not in str(e).lower():
                    raise
                folded = [{"type": "message", "role": "user",
                           "content": [{"type": "input_text", "text": f"{instructions}\n\n{user_text}"}] + pics}]
                resp = c.responses.create(model=model, reasoning={"effort": effort}, input=folded)
        except OpenAIError as e:
            raise HTTPException(502, f"Meta error: {e}")
    else:
        try:
            resp = client.responses.create(model=model, instructions=instructions, reasoning={"effort": effort},
                                           input=[{"role": "user", "content": [{"type": "input_text", "text": user_text}] + pics}])
        except OpenAIError as e:
            raise HTTPException(502, f"OpenAI error: {e}")
    return (resp.output_text or ""), _as_dict(getattr(resp, "usage", None))


def _generate(image, prompt: str, size: str, model: str, quality: str):
    """Call the image model. Returns (png_bytes, usage). Nothing is saved here."""
    if model in NANO_MODELS:
        return _generate_nano(image, prompt, size, model, quality)
    if model in META_MODELS:
        return _generate_muse(image, prompt, size, model, quality)
    if model in MAI_MODELS:
        return _generate_mai(image, prompt, size, model, quality)
    try:
        # `image` may be one tuple or a list of them (several photos of one product)
        result = client.images.edit(model=model, image=image, prompt=prompt, size=size, quality=quality)
    except OpenAIError as e:
        raise HTTPException(502, f"OpenAI error: {e}")
    return base64.b64decode(result.data[0].b64_json), getattr(result, "usage", None)


def _store(run_dir: Path, filename: str, png: bytes, usage, size: str, model: str, quality: str, note: str,
           ledger: list | None = None) -> float:
    """Save one generated image inside its run folder and log its cost. Returns cost in INR."""
    (run_dir / filename).write_bytes(png)
    cost, source, _ = log_cost(COST_LOG, model, quality, size, usage, note=f"{note} | {run_dir.name}/{filename}")
    if ledger is not None:
        _, _, tin, tout = compute_cost(usage, quality, model)
        ledger.append({"part": f"Image: {filename}", "model": model, "tokens_in": tin, "tokens_out": tout,
                       "cost_inr": cost, "source": source})
    return cost


@app.get("/cost")
def cost():
    """Total spent through this backend, from cost_log.csv."""
    return {"total_inr": round(total_so_far(COST_LOG), 2), "log_file": COST_LOG}


@app.get("/health")
def health():
    return {"ok": True}


# ---- web page + /api/* used by the browser UI (see webapp.py) ----
from webapp import PasswordMiddleware, router as web_router  # noqa: E402  (needs the helpers above)

app.add_middleware(PasswordMiddleware)
app.include_router(web_router)
from r1 import router as r1_router  # noqa: E402  (R1 tab: prompt A -> several prompts -> pick one -> image)
app.include_router(r1_router)
from rflow import router as rflow_router  # noqa: E402  (R2 tab: identify -> scenes -> image)
app.include_router(rflow_router)
from reset import router as reset_router  # noqa: E402  (reset button: wipe all runs and History)
app.include_router(reset_router)
from jewel import router as jewel_router  # noqa: E402  (Jewellery tab: 15 scene prompts -> scene -> flare / sunburst image)
app.include_router(jewel_router)
from imggen import router as imggen_router  # noqa: E402  (Image tab: photos + your prompt -> flare / sunburst image)
app.include_router(imggen_router)
from editorial import router as editorial_router  # noqa: E402  (Editorial tab: your prompts inserted into a master prompt)
app.include_router(editorial_router)
from aimodel import router as aimodel_router  # noqa: E402  (AI model tab: same as Editorial, different master prompt)
app.include_router(aimodel_router)
