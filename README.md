# Image compare

A small web app (FastAPI + one page) that turns product photos into new images with the OpenAI, Google and Meta models.
It shows what every step cost. Five tabs: **R1**, **R2**, **Jewellery**, **Image** and **History**.

## Setup

```bash
cd image-backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your real OPENAI_API_KEY in .env
uvicorn main:app --reload   # open http://localhost:8000/
```

`.env` keys: `OPENAI_API_KEY` (required), `USD_TO_INR`, `APP_PASSWORD` (the browser then asks for it; any user name),
`GEMINI_API_KEY` (Nano Banana + Gemini text models), `MODEL_API_KEY` (Muse image + Muse text models), `NANO_THINKING` (optional).
Models whose key is missing are greyed out in the page.

## The tabs

**R1: prompt A -> several prompts -> pick -> image.** Upload photos, write Prompt A, pick a text model and effort. The text model looks at each photo and
writes prompts (how many is whatever Prompt A asks for), shown as tiles. Click one or more tiles per photo; one image is made per chosen tile
(Prompt B + the chosen prompt + the photo), with the image model you pick in step 3 (Sunburst low, Flare low, Nano Banana, Muse). Every image shows its
cost breakdown (prompts step + image step), final prompt and picture. Defaults live in `r1_prompt_a.txt` and `r1_prompt_b.txt` and are editable in the page. Code: `r1.py`.

**R2: identify -> scenes -> image.** Three separate steps, each can be run again: 1) identify the product (category and subcategory, existing or new in
R2's library), 2) write several scenes after analysing the scenes already saved for that subcategory (the scene you pick is saved in `r2_library.json`),
3) your prompt + the chosen scene + the photo -> image. Default prompts: `scene_classify_prompt.txt`, `r_scene_prompt.txt`, `r1_prompt_b.txt`. Code: `rflow.py`.

**Jewellery: one of 15 scene prompts -> scene -> image.** Upload jewellery photos, pick 1 of 15 scene prompts (`jewel_prompts.json`, built by
`tools/make_jewel_prompts.py`), a text model and effort. It writes ONE scene; then the scene + an editable image prompt (`jewel_image_prompt.txt`) +
the photo go to Flare (low) or Sunburst (low). There is no scene library: to keep repeat runs different, each run gets a "creative brief"
(setting, colours, light, camera, display, props) with the least-used options from earlier runs of the same photo and prompt, plus the opening of
earlier scenes as a "never repeat" list. Code: `jewel.py`.

**Image: photos + your prompt -> image.** Your prompt is sent exactly as written, with the photo(s), to Flare (low) or Sunburst (low). One image per photo,
or all photos together as references for one image. Code: `imggen.py`.

**History.** Every run of every tab, newest first, with filters, search, cost, and an Open button that reopens it. Page code: `web/index.html`.

**Reset app** (top right): deletes every run, image, History entry and the cost log. The R2 scene library is kept unless you tick the box.

## Files

| File | What it does |
|---|---|
| `main.py` | App start-up, the model calls (`_generate` for images, `generate_text` for text), cost saving |
| `webapp.py` | The page, optional password, model lists, History list |
| `r1.py`, `rflow.py`, `jewel.py`, `imggen.py` | One module per tab (own `/api/...` routes) |
| `reset.py` | The Reset app button |
| `costing.py`, `imgchoices.py`, `textutil.py` | Prices and cost log, the image-model choices, small text helpers |
| `*_prompt*.txt`, `jewel_prompts.json` | The default prompts |

## Models and prices

- **Image:** `gpt-image-2.5-sunburst` and `-flare` (low), Nano Banana (`gemini-nano-banana-2.1`, 1K output, about $0.034 per image; carries Google's SynthID watermark),
  Muse Image (`muse-image-1.0`, flat $0.01 per image, no quality levels; the size only sets the aspect ratio).
- **Text:** `gpt-6.1-sol`, `gpt-6-astra`, `gpt-6-luna` (OpenAI); Gemini 4 Argon / 3.8 Flash (Google); Muse Spark / Wonder (Meta). Thinking tokens are counted as output.
- Prices live in `costing.py`. Cost is computed from the token usage the API returns; every call is appended to `cost_log.csv`.

## Running on EC2

```bash
cd image-backend && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add OPENAI_API_KEY and APP_PASSWORD
uvicorn main:app --host 0.0.0.0 --port 8000
```

Run it as a systemd service behind nginx with HTTPS (proxy read timeout 300 s). A run keeps going in the background, so a long run does not time out the browser.
Deploy an update: `git pull`, `pip install -r requirements.txt`, `sudo systemctl restart imagecompare`.

## Where things are saved

`outputs/<tab>_<n>_<name>/` holds the input photos, every generated image and a small JSON file with the whole run (`r1.json`, `job.json`, `jw.json`, `ig.json`).
`outputs/` and `cost_log.csv` live on the server's disk and are not in git. Back them up if you need them.
