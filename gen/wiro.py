"""Wiro.ai client for text-to-image generation and image editing.

Reads ``WIRO_KEY`` and (optionally) ``WIRO_SECRET`` from the environment (see
``.env``). With a secret, requests use Wiro's signature auth
(``x-api-key`` + ``x-nonce`` + ``x-signature = HMAC-SHA256(key, secret+nonce)``);
without one, only ``x-api-key`` is sent. Exposes the same call and result
shape as ``gen/fal.py`` / ``gen/venice.py`` so ``llm/tools.py`` can use any.
Select it with ``IMAGE_PROVIDER=wiro``.

Wiro runs are asynchronous: ``POST /Run/{owner}/{model}`` returns a task id,
which is polled via ``POST /Task/Detail`` until it reaches a terminal status.
Outputs are hosted on Wiro's CDN (kept for a month); like Venice, results are
downloaded and saved under ``data/generated/`` and the returned ``url``
entries are absolute local file paths. Those paths can be passed back in as
``edit_image`` references (only files inside that directory), as can any
public http(s) URL.

The default model (override with ``WIRO_IMAGE_MODEL`` / ``WIRO_EDIT_MODEL``,
as ``owner/slug``) is Seedream 5.5 Uncensored Advanced: an unfiltered model
that handles both generation and editing (reference images go in its
``inputImage`` field), so this is the provider for NSFW content. It takes
explicit ``width``/``height`` in pixels rather than an aspect ratio. Wiro's catalog and per-model parameters:
https://wiro.ai/docs/models (``POST /Tool/Detail``).
"""

import asyncio
import hashlib
import hmac
import os
import time
from pathlib import Path
from typing import Any

import dotenv
import httpx

from requestlog import log_request

from .venice import OUTPUT_DIR, _save

dotenv.load_dotenv()

WIRO_KEY = os.getenv("WIRO_KEY")
WIRO_SECRET = os.getenv("WIRO_SECRET")

WIRO_BASE_URL = "https://api.wiro.ai/v1"

DEFAULT_MODEL = os.getenv("WIRO_IMAGE_MODEL", "bytedance/seedream-5-5-uncensored-advanced")

DEFAULT_EDIT_MODEL = os.getenv("WIRO_EDIT_MODEL", DEFAULT_MODEL)

REQUEST_TIMEOUT = 60.0

POLL_INTERVAL = 2.0

# Give up waiting for a task after this long (seconds).
TASK_TIMEOUT = 600.0

# Max reference images the default model accepts.
MAX_INPUT_IMAGES = 10

# Terminal task statuses. `task_end` fires *before* post-processing, so it is
# deliberately not one of them.
_TERMINAL_STATUSES = {"task_postprocess_end", "task_cancel"}

# fal-style `image_size` presets (what the LLM tool schema offers) mapped to
# aspect ratios (width, height).
_ASPECT_RATIOS = {
    "square_hd": (1, 1),
    "square": (1, 1),
    "portrait_4_3": (3, 4),
    "portrait_16_9": (9, 16),
    "landscape_4_3": (4, 3),
    "landscape_16_9": (16, 9),
}

# Target pixel budget per resolution tier. The model requires
# 921,600 <= width*height <= 4,624,220; "4K" is clamped to that ceiling.
_PIXELS = {"1K": 1024 * 1024, "2K": 2048 * 2048, "4K": 4_600_000}

_SIZE_MULTIPLE = 16


def get_model() -> str:
    """Return the Wiro model used by default for image generation."""
    return DEFAULT_MODEL


def get_edit_model() -> str:
    """Return the Wiro model used by default for `edit_image`."""
    return DEFAULT_EDIT_MODEL


def _headers() -> dict[str, str]:
    if not WIRO_KEY:
        raise RuntimeError("WIRO_KEY is not set in the environment (.env)")
    headers = {"x-api-key": WIRO_KEY}
    if WIRO_SECRET:
        nonce = str(int(time.time()))
        headers["x-nonce"] = nonce
        headers["x-signature"] = hmac.new(
            WIRO_KEY.encode(), (WIRO_SECRET + nonce).encode(), hashlib.sha256
        ).hexdigest()
    return headers


def _client() -> httpx.AsyncClient:
    # Auth headers embed a nonce, so they're computed per request below.
    return httpx.AsyncClient(base_url=WIRO_BASE_URL, timeout=REQUEST_TIMEOUT)


def _check(response: httpx.Response) -> dict:
    if not response.is_success:
        raise RuntimeError(
            f"Wiro {response.request.url.path} failed ({response.status_code}): {response.text[:500]}"
        )
    data = response.json()
    if data.get("result") is False or data.get("errors"):
        raise RuntimeError(f"Wiro {response.request.url.path} failed: {data.get('errors')}")
    return data


def _split_references(references: list[str]) -> tuple[list[str], list[Path]]:
    """Split `edit_image` references into public URLs and generated local files.

    Local paths are restricted to OUTPUT_DIR so an LLM-supplied path can't be
    used to read (and ship to Wiro) arbitrary files.
    """
    urls: list[str] = []
    files: list[Path] = []
    for reference in references:
        if reference.startswith(("http://", "https://")):
            urls.append(reference)
            continue
        path = Path(reference).resolve()
        if not path.is_relative_to(OUTPUT_DIR) or not path.is_file():
            raise ValueError(f"Not a known image URL or generated image path: {reference}")
        files.append(path)
    return urls, files


async def _run_task(
    client: httpx.AsyncClient, model: str, params: dict[str, str], urls: list[str], files: list[Path]
) -> str:
    """Submit one run, wait for it, and return its output image's CDN URL."""
    endpoint = f"/Run/{model}"
    if files:
        # File inputs need multipart: every field is text except the files,
        # and repeated `inputImage` fields carry URLs and files alike.
        fields = [(key, (None, value)) for key, value in params.items()]
        fields += [("inputImage", (None, url)) for url in urls]
        fields += [("inputImage", (path.name, path.read_bytes())) for path in files]
        response = await client.post(endpoint, headers=_headers(), files=fields)
    else:
        body: dict[str, Any] = dict(params)
        if urls:
            body["inputImage"] = urls[0] if len(urls) == 1 else urls
        response = await client.post(endpoint, headers=_headers(), json=body)
    task_id = _check(response)["taskid"]

    deadline = time.monotonic() + TASK_TIMEOUT
    while True:
        await asyncio.sleep(POLL_INTERVAL)
        response = await client.post("/Task/Detail", headers=_headers(), json={"taskid": task_id})
        tasks = _check(response).get("tasklist") or []
        task = tasks[0] if tasks else {}
        if task.get("status") in _TERMINAL_STATUSES:
            break
        if time.monotonic() > deadline:
            raise RuntimeError(f"Wiro task {task_id} timed out (last status {task.get('status')})")

    outputs = task.get("outputs") or []
    if task.get("status") == "task_cancel" or str(task.get("pexit")) != "0" or not outputs:
        detail = (task.get("debugerror") or task.get("debugoutput") or "")[:500]
        raise RuntimeError(
            f"Wiro task {task_id} failed (status {task.get('status')}, pexit {task.get('pexit')}): {detail}"
        )
    return outputs[0]["url"]


async def _run_and_save(
    model: str, params: dict[str, str], urls: list[str], files: list[Path], num_images: int
) -> dict:
    """Run `num_images` tasks (the model yields one image per run) and save results."""

    async def one(client: httpx.AsyncClient) -> dict:
        url = await _run_task(client, model, params, urls, files)
        download = await client.get(url, timeout=REQUEST_TIMEOUT)
        if not download.is_success:
            raise RuntimeError(f"Wiro output download failed ({download.status_code}): {url}")
        return {"url": _save(download.content)}

    async with _client() as client:
        images = await asyncio.gather(*(one(client) for _ in range(num_images)))
    return {"images": list(images)}


def _base_params(
    prompt: str, image_size: str, resolution: str | None, extra_arguments: dict[str, Any]
) -> dict[str, str]:
    ratio_w, ratio_h = _ASPECT_RATIOS.get(image_size, (1, 1))
    pixels = _PIXELS.get((resolution or "").upper(), _PIXELS["1K"])
    scale = (pixels / (ratio_w * ratio_h)) ** 0.5
    width = round(ratio_w * scale / _SIZE_MULTIPLE) * _SIZE_MULTIPLE
    height = round(ratio_h * scale / _SIZE_MULTIPLE) * _SIZE_MULTIPLE
    params = {
        "prompt": prompt,
        "width": str(width),
        "height": str(height),
        "outputFormat": "png",
        "watermark": "false",
    }
    # Wiro takes every param as a string (booleans included).
    params.update({key: str(value) for key, value in extra_arguments.items()})
    return params


async def generate_image_async(
    prompt: str,
    *,
    model: str | None = None,
    image_size: str = "square_hd",
    num_images: int = 1,
    resolution: str | None = None,
    **extra_arguments: Any,
) -> dict:
    """Generate image(s) from a text prompt using a Wiro model.

    `resolution` ("1K"/"2K"/"4K", default 1K) sets the pixel budget, which
    `image_size` splits into width x height. The model returns one image
    per run, so `num_images` > 1 makes that many runs.

    Returns ``{"images": [{"url": <local file path>}, ...]}``.
    """
    model = model or DEFAULT_MODEL
    params = _base_params(prompt, image_size, resolution, extra_arguments)
    with log_request("image.generate", "wiro", model):
        return await _run_and_save(model, params, [], [], num_images)


async def edit_image_async(
    prompt: str,
    image_urls: list[str],
    *,
    model: str | None = None,
    image_size: str = "square_hd",
    num_images: int = 1,
    resolution: str | None = None,
    **extra_arguments: Any,
) -> dict:
    """Edit or compose from reference image(s) via the model's `inputImage`.

    `image_urls` entries are public http(s) URLs or previously generated
    local paths (uploaded as files). The output size comes from
    `image_size` (the model can't follow the input's shape). Returns
    ``{"images": [{"url": <local file path>}, ...]}``.
    """
    if not image_urls:
        raise ValueError("edit_image requires at least one reference image URL")
    if len(image_urls) > MAX_INPUT_IMAGES:
        raise ValueError(f"Wiro accepts at most {MAX_INPUT_IMAGES} reference images")
    model = model or DEFAULT_EDIT_MODEL
    urls, files = _split_references(image_urls)
    params = _base_params(prompt, image_size, resolution, extra_arguments)
    with log_request("image.edit", "wiro", model):
        return await _run_and_save(model, params, urls, files, num_images)
