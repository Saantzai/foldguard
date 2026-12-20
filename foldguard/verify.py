"""Hash-based run receipt verifier (`foldguard verify`)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from foldguard.models import FoldGuardUsageError
from foldguard.seal import NOT_DECLARED, compute_receipt_hash, sha256_file

REQUIRED_META_FIELDS = ("model_version", "weights_sha256", "seed")

EXIT_VERIFIED = 0
EXIT_MISMATCH = 1
EXIT_INCOMPLETE = 2
EXIT_INTACT_WITH_FINDINGS = 3
EXIT_INTACT_UNCHECKED = 4


def _load_receipt_validator(filename: str) -> Draft202012Validator:
    raw = (
        resources.files("foldguard.schemas")
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )
    schema = json.loads(raw)
    return Draft202012Validator(schema)


_RECEIPT_VALIDATORS: dict[int, Draft202012Validator] = {
    1: _load_receipt_validator("receipt_v1.json"),
    2: _load_receipt_validator("receipt_v2.json"),
}


@dataclass
class VerifyResult:
    """Structured outcome of `foldguard verify`."""

    exit_code: int
    status: str
    receipt_path: str
    receipt_hash: str | None = None
    fail_count: int = 0
    warn_count: int = 0
    details: list[str] = field(default_factory=list)


def verify_receipt(
    receipt_path: Path,
    input_path: Path | None = None,
    output_path: Path | None = None,
    run_meta_path: Path | None = None,
    strict: bool = False,
    require_meta: bool = False,
) -> VerifyResult:
    """Verify a FoldGuard receipt (v1 or v2) against schema, receipt_hash, and passed artifacts.

    Exit code precedence: 2 (INCOMPLETE) > 1 (MISMATCH) > 3 (INTACT_WITH_FINDINGS)
                          > 4 (INTACT_UNCHECKED) > 0 (VERIFIED).
    Never compares environment fields with the current machine.
    """
    rpath_str = str(receipt_path)

    if not receipt_path.exists() or not receipt_path.is_file():
        return VerifyResult(
            exit_code=EXIT_INCOMPLETE,
            status="INCOMPLETE",
            receipt_path=rpath_str,
            details=[f"receipt file not found: {receipt_path}"],
        )

    try:
        raw_text = receipt_path.read_text(encoding="utf-8")
        receipt = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return VerifyResult(
            exit_code=EXIT_INCOMPLETE,
            status="INCOMPLETE",
            receipt_path=rpath_str,
            details=[f"invalid receipt JSON: {exc}"],
        )

    if not isinstance(receipt, dict):
        return VerifyResult(
            exit_code=EXIT_INCOMPLETE,
            status="INCOMPLETE",
            receipt_path=rpath_str,
            details=["schema error: receipt top-level value must be a JSON object"],
        )

    raw_ver = receipt.get("receipt_version")
    validator = (
        _RECEIPT_VALIDATORS.get(raw_ver)
        if isinstance(raw_ver, int) and not isinstance(raw_ver, bool)
        else None
    )
    if validator is None:
        return VerifyResult(
            exit_code=EXIT_INCOMPLETE,
            status="INCOMPLETE",
            receipt_path=rpath_str,
            details=[f"schema error at $.receipt_version: expected 1 or 2, got {raw_ver!r}"],
        )

    schema_errors = sorted(
        validator.iter_errors(receipt),
        key=lambda e: [str(p) for p in e.path],
    )
    if schema_errors:
        details = []
        for err in schema_errors:
            loc = "$." + ".".join(str(p) for p in err.path) if err.path else "$"
            details.append(f"schema error at {loc}: {err.message}")
        return VerifyResult(
            exit_code=EXIT_INCOMPLETE,
            status="INCOMPLETE",
            receipt_path=rpath_str,
            details=details,
        )

    # Schema is valid: extract rule counts and evaluate all checks.
    rules: dict[str, str] = receipt["preflight"]["rules"]
    fail_count = sum(1 for v in rules.values() if v == "FAIL")
    warn_count = sum(1 for v in rules.values() if v == "WARN")
    recorded_hash: str = receipt["receipt_hash"]

    incomplete = False
    mismatch = False
    details: list[str] = []

    if require_meta:
        meta = receipt["run_metadata"]
        missing_meta = [k for k in REQUIRED_META_FIELDS if meta.get(k) == NOT_DECLARED]
        if missing_meta:
            incomplete = True
            details.append(
                f"required metadata missing (NOT_DECLARED): {', '.join(missing_meta)}"
            )

    recomputed_hash = compute_receipt_hash(receipt)
    if recomputed_hash != recorded_hash:
        mismatch = True
        details.append(
            f"receipt_hash mismatch: recorded={recorded_hash}, recomputed={recomputed_hash}"
        )
    else:
        details.append(f"receipt_hash intact: {recorded_hash}")

    passed_artifacts = [
        ("input", input_path),
        ("output", output_path),
        ("run_meta", run_meta_path),
    ]
    checked_count = 0
    for slot, path in passed_artifacts:
        if path is None:
            continue
        checked_count += 1
        if not path.exists() or not path.is_file():
            incomplete = True
            details.append(f"artifact file not found: {path}")
            continue
        sealed_entry = receipt["artifacts"].get(slot)
        if sealed_entry is None:
            mismatch = True
            details.append(
                f"artifact {slot} mismatch: receipt recorded null, cannot match '{path}'"
            )
            continue
        try:
            actual_sha, actual_size = sha256_file(path)
        except FoldGuardUsageError as exc:
            incomplete = True
            details.append(f"artifact file not found: {path} ({exc})")
            continue
        if actual_sha != sealed_entry["sha256"]:
            mismatch = True
            details.append(
                f"artifact {slot} mismatch: expected={sealed_entry['sha256']}, "
                f"actual={actual_sha} ({path})"
            )
        else:
            details.append(f"artifact {slot} match: {actual_sha} ({actual_size} bytes)")

    if checked_count == 0:
        details.append("no artifact files passed; file hashes were not checked")

    has_findings = (
        fail_count > 0
        or receipt["preflight"]["status"] == "FAIL"
        or (strict and (warn_count > 0 or receipt["preflight"]["status"] == "WARN"))
    )
    if has_findings:
        details.append(
            f"preflight recorded findings: fail={fail_count}, warn={warn_count}"
            + (" (--strict active)" if strict else "")
        )

    # Strict exit-code precedence: 2 > 1 > 3 > 4 > 0
    if incomplete:
        exit_code, status = EXIT_INCOMPLETE, "INCOMPLETE"
    elif mismatch:
        exit_code, status = EXIT_MISMATCH, "MISMATCH"
    elif has_findings:
        exit_code, status = EXIT_INTACT_WITH_FINDINGS, "INTACT_WITH_FINDINGS"
    elif checked_count == 0:
        exit_code, status = EXIT_INTACT_UNCHECKED, "INTACT_UNCHECKED"
    else:
        exit_code, status = EXIT_VERIFIED, "VERIFIED"

    return VerifyResult(
        exit_code=exit_code,
        status=status,
        receipt_path=rpath_str,
        receipt_hash=recorded_hash,
        fail_count=fail_count,
        warn_count=warn_count,
        details=details,
    )


def render_verify_result(result: VerifyResult) -> str:
    """Render pure-ASCII output: one status line first, then indented details."""
    lines = [
        f"{result.status} | fail={result.fail_count} warn={result.warn_count} | receipt={result.receipt_path}"
    ]
    for item in result.details:
        lines.append(f"  - {item}")
    return "\n".join(lines)
