"""Shared HTTP retry, exponential backoff, and HTTP 429 helper for data adapters."""

from __future__ import annotations

import time
from typing import Any

from ..utils._lazy import require
from ..utils.logging import get_logger

log = get_logger(__name__)
_RETRY_STATUS = frozenset({500, 502, 503, 504})


def _retry_after(resp: Any, backoff: float, attempt: int) -> float:
    header = resp.headers.get("Retry-After") if getattr(resp, "headers", None) else None
    if header:
        try:
            return float(header)
        except (TypeError, ValueError):
            pass
    return backoff * (2**attempt)


def request_with_retry(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    retries: int = 3,
    backoff: float = 1.0,
    source: str = "HTTP",
) -> Any:
    """GET (or POST when ``json`` is given) ``url`` with 429/5xx/network retry and backoff."""
    requests = require("requests", hint="pip install requests")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = (
                requests.get(url, params=params, headers=headers, timeout=timeout)
                if json is None
                else requests.post(url, params=params, json=json, headers=headers, timeout=timeout)
            )
            if resp.status_code == 429:
                wait = _retry_after(resp, backoff, attempt)
                log.warning("%s rate-limited (429); sleeping %.1fs.", source, wait)
                last_err = RuntimeError("rate-limited (429)")
                time.sleep(wait)
                continue
            if resp.status_code in _RETRY_STATUS:
                wait = backoff * (2**attempt)
                log.warning(
                    "%s returned %d; retrying in %.1fs (attempt %d/%d).",
                    source,
                    resp.status_code,
                    wait,
                    attempt + 1,
                    retries,
                )
                last_err = RuntimeError(f"server error {resp.status_code}")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except Exception as e:
            last_err = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                break
            if attempt < retries - 1:
                wait = backoff * (2**attempt)
                log.debug("%s request error: %s; retrying in %.1fs.", source, e, wait)
                time.sleep(wait)
    raise RuntimeError(f"{source} request to {url} failed after {retries} attempts: {last_err}")


def get_json(url: str, **kwargs: Any) -> Any:
    """GET ``url`` and return parsed JSON."""
    return request_with_retry(url, **kwargs).json()
