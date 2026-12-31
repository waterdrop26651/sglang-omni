"""Configure the selected SGLive checkout before importing its gateway."""

from __future__ import annotations

import os
from urllib.parse import urlsplit

from gateway import config

MODEL = os.environ.get("REPLAY_MODEL", "deepseek-flash")
SERVICE = os.environ.get("REPLAY_BASE_URL", "https://replay.invalid/v1").rstrip("/")
parts = urlsplit(SERVICE)
if (
    parts.scheme not in ("https", "http")
    or not parts.hostname
    or parts.username is not None
    or parts.password is not None
    or parts.query
    or parts.fragment
    or (
        parts.scheme == "http"
        and parts.hostname not in ("localhost", "127.0.0.1", "::1")
    )
):
    raise ValueError(
        "Use an HTTPS model base URL or local loopback, without credentials, query or fragment"
    )
config.settings = config.Settings(
    desktop=True,
    native_client=True,
    task_progress=True,
    executor_base_url=SERVICE,
    executor_model=MODEL,
    executor_reasoning="none",
    speculate=False,
    draft_steps=False,
    max_steps=6,
)
if "speech_in_steps" in config.Settings.model_fields:
    config.settings = config.settings.model_copy(update={"speech_in_steps": True})

# isort: split
# These imports read config.settings at module import time.
from gateway.executor import executor as executor  # noqa: E402
from gateway.executor.tabs import Tabs as Tabs  # noqa: E402
from gateway.session import routing as routing  # noqa: E402
from gateway.session.gateway import Gateway as Gateway  # noqa: E402
from test_desktop_stop import Desktop as Desktop  # noqa: E402
from test_desktop_stop import Target as Target  # noqa: E402
