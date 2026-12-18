"""POST /api/reset : make the app completely fresh (History, runs, images, costs, in-memory state).
The R2 scene library is kept unless "libraries" is true. Refused while anything is still running."""
import shutil
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException

import aimodel
import editorial
import imggen
import jewel
import main as core
import r1
import rflow

router = APIRouter()
BASE = Path(core.COST_LOG).parent
_MODULES = (r1, rflow, jewel, imggen, editorial, aimodel)


def _busy() -> bool:
    for m in _MODULES:
        for job in list(m.JOBS.values()):
            if any(it.get("running") for it in job.get("items", [])):
                return True
    return False


@router.post("/api/reset")
def reset_all(confirm: str = Form(""), libraries: bool = Form(False)):
    if confirm.strip() != "RESET":
        raise HTTPException(400, 'Type RESET to confirm.')
    if _busy():
        raise HTTPException(409, "Something is still running. Wait until it finishes, then reset.")
    locks = [m.LOCK for m in _MODULES]
    for lk in locks:
        lk.acquire()
    try:
        for p in core.OUTPUT_DIR.iterdir():
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.name != ".gitkeep":
                p.unlink(missing_ok=True)
        for p in BASE.glob("cost_log*.csv"):
            p.unlink(missing_ok=True)
        if libraries:
            (BASE / "r2_library.json").unlink(missing_ok=True)
        for m in _MODULES:
            m.JOBS.clear()
    finally:
        for lk in reversed(locks):
            lk.release()
    return {"ok": True, "libraries_deleted": bool(libraries)}
