"""Deterministic test harness blocking external network calls and clearing provider keys."""
from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import pytest

_PROVIDER_ENV_VARS = (
    "BASETEN_API_KEY",
    "BASETEN_KEY",
    "MUSE_SPARK_API_KEY",
    "OPENAI_API_KEY",
    "FIREWORKS_API_KEY",
    "FIREWORKS_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
)


@pytest.fixture(autouse=True)
def isolate_offline_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear ambient API keys and block all non-loopback urllib traffic."""
    for env_name in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(env_name, raising=False)

    loopback_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _loopback_only_urlopen(request: Any, *args: Any, **kwargs: Any) -> Any:
        url = request.full_url if hasattr(request, "full_url") else str(request)
        host = urllib.parse.urlsplit(url).hostname
        if host not in {"localhost", "127.0.0.1", "::1"}:
            raise urllib.error.URLError(f"External network blocked in offline test suite: {host}")
        return loopback_opener.open(request, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", _loopback_only_urlopen)
