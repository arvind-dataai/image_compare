"""The image models you can pick in step 3 of R1 and R2 and in the Jewellery tab: id -> (model, quality). Cost estimates come from costing.estimate_inr."""
from costing import estimate_inr

CHOICES = {
    "sunburst-low": ("gpt-image-2.5-sunburst", "low", "Sunburst · low"),
    "flare-low": ("gpt-image-2.5-flare", "low", "Flare · low"),
    "nano": ("gemini-nano-banana-2.1", "low", "Nano Banana (1K)"),
    "muse": ("muse-image-1.0", "low", "Muse Image"),
    "muse2": ("muse-image-2.0", "low", "Muse Image 2"),
    # extra models, offered in the Image tab only (see ALL)
    "sunburst-medium": ("gpt-image-2.5-sunburst", "medium", "Sunburst · medium"),
    "flare-medium": ("gpt-image-2.5-flare", "medium", "Flare · medium"),
    "nano-2k": ("gemini-nano-banana-2.1", "medium", "Nano Banana 2.1 (2K)"),
    "nano-4k": ("gemini-nano-banana-2.1", "high", "Nano Banana 2.1 (4K)"),
    "pro-1k": ("gemini-3-pro-image", "low", "Nano Banana Pro (1K)"),
    "pro-2k": ("gemini-3-pro-image", "medium", "Nano Banana Pro (2K)"),
    "pro-4k": ("gemini-3-pro-image", "high", "Nano Banana Pro (4K)"),
    "lite": ("gemini-3.1-flash-lite-image", "low", "Nano Banana 2 Lite (1K)"),
    "mai": ("mai-image-2.7", "low", "Microsoft MAI Image 2.7"),
    "mai-flash": ("mai-image-2.7-flash", "low", "Microsoft MAI Image 2.7 Flash"),
}
DEFAULT = "sunburst-low"
BASIC = ("sunburst-low", "flare-low", "nano", "muse", "muse2")      # what R1, R2 and the Jewellery tab offer


def pick(cid: str):
    """(model, quality) for a choice id; an empty id means the default."""
    from fastapi import HTTPException
    c = CHOICES.get(cid or DEFAULT)
    if not c:
        raise HTTPException(400, "Choose the image model.")
    return c[0], c[1]


def for_page(ids=BASIC) -> list:
    """The choices for a dropdown: the four basic ones, or pass ids=tuple(CHOICES) for every model."""
    return [{"id": k, "model": m, "quality": q, "label": lab, "est_inr_1024": round(estimate_inr(q, m), 4), "flat": not m.startswith("gpt-image")}
            for k, (m, q, lab) in CHOICES.items() if k in ids]
