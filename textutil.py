"""Small text helpers shared by R1 and R2: spelling-proof names for categories, and reading JSON out of a model reply.
No web code, no AI calls."""
import json
import re

CLASSIFY_KEYS = ["category", "subcategory", "product_description"]


# ---------------------------------------------------------------- names
def key_of(name: str) -> str:
    """Spelling-proof key: 'Bangle', 'bangles ' and 'BANGLES' all give 'bangle'."""
    k = re.sub(r"[^a-z0-9]+", "", str(name).lower().replace("&", "and"))
    if len(k) > 3:
        if k.endswith("ies"):
            return k[:-3] + "y"
        if re.search(r"(ss|x|ch|sh|z)es$", k):
            return k[:-2]
        if k.endswith("s") and not k.endswith("ss"):
            return k[:-1]
    return k


def clean_name(name: str) -> str:
    s = re.sub(r"\s+", " ", str(name)).strip(" .,-_/")
    return s[:60].title() if s and s == s.lower() else s[:60]



def parse_json(text: str) -> dict:
    """Pull the JSON object out of a model reply (tolerates ```json fences and chatter around it)."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    if "{" not in t:
        raise ValueError("the reply contains no JSON object")
    dec, err, best = json.JSONDecoder(), None, None
    for m in re.finditer(r"\{", t):          # first complete JSON object, even if more text or a second object follows
        try:
            obj, _ = dec.raw_decode(t[m.start():])
        except ValueError as e:
            err = err or e
            continue
        if isinstance(obj, dict):
            if "prompts" in obj or "scenes" in obj or best is None:
                best = best or obj
                if "prompts" in obj or "scenes" in obj:
                    return obj
    if best is not None:
        return best
    raise ValueError(str(err) if err else "the reply contains no JSON object")
