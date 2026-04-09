"""Transport / server compatibility probe for CatchMe L0 (one screenshot).

CatchMe level-0 summarization sends a single ``user`` message whose ``content``
is a *list* of parts: header text, one mouse-event line, then an OpenAI-style
``image_url`` block with a data-URL (same path as ``summarize._summarize_mouse_clusters``).

Tests here:
  * **Shape (always on):** the wire payload matches what the summarizer builds for one image.
  * **Live Ollama (opt-in):** one real ``LLM.complete`` call to the configured endpoint.

Set ``CATCHME_LIVE_OLLAMA=1`` and run::

    pytest catchme/tests/test_ollama_catchme_l0_transport.py -q -m integration

Failures usually indicate Ollama version, model multimodal support, or HTTP limits—not CatchMe tree logic.
"""

from __future__ import annotations

import base64
import os
import socket
import time
from pathlib import Path

import pytest

from catchme.pipelines.summarize import _encode_image, _get_prompt
from catchme.services.llm import LLM

# Smallest valid 1x1 RGBA PNG (no Pillow dependency for the probe).
_MIN_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
    b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _build_l0_user_content_one_screenshot(
    image_path: Path,
    *,
    sys_prompt: str,
    cluster_duration_s: float,
    ts_unix: float,
    action: str = "click",
    x: int = 420,
    y: int = 240,
    button: str | None = "left",
) -> list[dict]:
    """Mirror ``summarize._summarize_mouse_clusters`` for exactly one shown frame.

    Order: text (header) -> text (mouse line) -> image_url, matching production.
    """
    n_shown = 1
    header = f"{sys_prompt}\n\nMouse cluster ({n_shown} events shown, {cluster_duration_s:.1f}s):\n"

    ts_str = time.strftime("%H:%M:%S", time.localtime(ts_unix))
    extra = ""
    if button:
        extra += f" button={button}"
    desc = f"- {ts_str}  {action}{extra} at ({x}, {y})\n"

    return [
        {"type": "text", "text": header},
        {"type": "text", "text": desc},
        _encode_image(str(image_path)),
    ]


@pytest.fixture()
def tiny_png_path(tmp_path: Path) -> Path:
    p = tmp_path / "catchme_l0_probe.png"
    p.write_bytes(_MIN_PNG_1X1)
    return p


def test_l0_multimodal_message_shape_matches_summarize_pipeline(tiny_png_path: Path) -> None:
    """Offline: payload matches CatchMe L0 (one screenshot) without calling any server."""
    sys_prompt = _get_prompt("l0_mouse_cluster", "Describe the mouse interaction.")
    now = time.time()
    parts = _build_l0_user_content_one_screenshot(
        tiny_png_path,
        sys_prompt=sys_prompt,
        cluster_duration_s=0.0,
        ts_unix=now,
    )

    assert len(parts) == 3
    assert parts[0]["type"] == "text"
    assert sys_prompt in parts[0]["text"]
    assert "Mouse cluster (1 events shown" in parts[0]["text"]

    assert parts[1]["type"] == "text"
    assert "click" in parts[1]["text"]
    assert "420" in parts[1]["text"] and "240" in parts[1]["text"]

    assert parts[2]["type"] == "image_url"
    assert parts[2]["image_url"]["detail"] == "auto"
    url = parts[2]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    raw_b64 = url.split(",", 1)[1]
    assert base64.b64decode(raw_b64) == _MIN_PNG_1X1


def _ollama_host_port() -> tuple[str, int]:
    raw = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    if "://" in raw:
        raw = raw.split("://", 1)[1]
    host, _, port_s = raw.partition(":")
    port = int(port_s or "11434")
    return host, port


def _tcp_open(host: str, port: int, timeout_s: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


@pytest.mark.integration
def test_live_ollama_accepts_catchme_l0_one_screenshot_message(
    tiny_png_path: Path,
) -> None:
    """Live: one L0-style multimodal chat completion via configured OpenAI-compatible URL.

    Uses ``LLM()`` so ``api_url`` / keys come from CatchMe config (typically Ollama at
    ``http://localhost:11434/v1``). Model name: ``CATCHME_TEST_MODEL`` if set, else
    ``config.json`` ``llm.model`` (lets you try e.g. ``qwen3.5:4b`` without editing config).

    Interpreting failures:
      * Connection refused / timeout → transport (Ollama not running, wrong port).
      * HTTP 4xx/5xx or model error in body → server or model (tag not multimodal, Ollama bug).
      * Empty assistant content → model/version edge case or max_tokens too low.
    """
    if os.environ.get("CATCHME_LIVE_OLLAMA") != "1":
        pytest.skip("Set CATCHME_LIVE_OLLAMA=1 to run live Ollama multimodal probe")

    host, port = _ollama_host_port()
    assert _tcp_open(host, port), (
            f"No TCP listener at {host}:{port} (OLLAMA_HOST={os.environ.get('OLLAMA_HOST', '')!r}). "
            "Start Ollama or point OLLAMA_HOST at the running server."
        )

    sys_prompt = _get_prompt("l0_mouse_cluster", "Describe the mouse interaction.")
    parts = _build_l0_user_content_one_screenshot(
        tiny_png_path,
        sys_prompt=sys_prompt,
        cluster_duration_s=0.0,
        ts_unix=time.time(),
    )
    messages = [{"role": "user", "content": parts}]

    model_override = os.environ.get("CATCHME_TEST_MODEL", "").strip()
    llm = LLM(model=model_override) if model_override else LLM()
    text = llm.complete(
        messages,
        temperature=0.3,
        max_tokens=200,
    ).strip()

    assert text, (
        "Model returned empty assistant text. Check Ollama logs, model tag, and whether "
        "this build supports OpenAI-style image_url for chat completions."
    )
    assert len(text) > 10, "Suspiciously short reply; inspect model output for errors or refusals."
