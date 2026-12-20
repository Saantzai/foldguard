"""Static shields.io badge generator backed by `foldguard verify` (`foldguard badge`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from foldguard.verify import VerifyResult, verify_receipt

BADGE_FORMATS = ("md", "json")

_STATUS_COLORS = {
    "VERIFIED": "brightgreen",
    "MISMATCH": "red",
    "INCOMPLETE": "lightgrey",
    "INTACT_WITH_FINDINGS": "orange",
    "INTACT_UNCHECKED": "blue",
}


def _shields_escape(text: str) -> str:
    escaped = text.replace("-", "--").replace("_", "__")
    return quote(escaped, safe="")


def build_badge_data(result: VerifyResult) -> dict[str, Any]:
    """Build deterministic static shields.io badge metadata from a VerifyResult (no network calls)."""
    status = result.status
    color = _STATUS_COLORS.get(status, "lightgrey")
    message = f"{status} ({result.fail_count} fail, {result.warn_count} warn)"
    badge_url = f"https://img.shields.io/badge/FoldGuard-{_shields_escape(message)}-{color}"
    markdown = f"![FoldGuard: {message}]({badge_url})"
    return {
        "label": "FoldGuard",
        "status": status,
        "verify_exit_code": result.exit_code,
        "fail": result.fail_count,
        "warn": result.warn_count,
        "message": message,
        "color": color,
        "badge_url": badge_url,
        "markdown": markdown,
    }


def run_badge(
    receipt_path: Path,
    input_path: Path | None = None,
    output_path: Path | None = None,
    run_meta_path: Path | None = None,
    strict: bool = False,
    require_meta: bool = False,
    fmt: str = "md",
) -> str:
    """Verify the receipt and render a static badge in Markdown or JSON (pure ASCII, offline)."""
    result = verify_receipt(
        receipt_path=receipt_path,
        input_path=input_path,
        output_path=output_path,
        run_meta_path=run_meta_path,
        strict=strict,
        require_meta=require_meta,
    )
    data = build_badge_data(result)
    if fmt == "json":
        return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True)
    return str(data["markdown"])
