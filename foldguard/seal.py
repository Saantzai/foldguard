"""Hash-based run receipt generator (`foldguard seal`)."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from foldguard import __version__
from foldguard.models import FoldGuardUsageError, RULE_REGISTRY, Severity
from foldguard.parsers import load_structured
from foldguard.preflight import SUPPORTED_MODELS, run_preflight

NOT_DECLARED = "NOT_DECLARED"
RUN_META_KEYS = ("model_version", "weights_sha256", "seed", "flags")

# Explicit mapping of all preflight rules in RULE_REGISTRY to canonical model keys.
# All FG-DIFF-* rules are NOT_APPLICABLE during single-run preflight sealing.
PREFLIGHT_RULE_MODEL: dict[str, str] = {
    "FG-PRE-AF3-001": "af3",
    "FG-PRE-AF3-002": "af3",
    "FG-PRE-AF3-003": "af3",
    "FG-PRE-AF3-004": "af3",
    "FG-PRE-BOLTZ-001": "boltz2",
    "FG-PRE-BOLTZ-002": "boltz2",
    "FG-PRE-CHAI-001": "chai",
    "FG-PRE-CHAI-002": "chai",
    "FG-PRE-OF3-001": "openfold3",
    "FG-PRE-OF3-002": "openfold3",
    "FG-PRE-BINDCRAFT-001": "bindcraft",
    "FG-PRE-MPNN-001": "ligandmpnn",
    "FG-PRE-EVO2-001": "evo2",
}


def sha256_file(path: Path) -> tuple[str, int]:
    """Hash a file as raw bytes (binary mode, never decoded) and return (hex_sha256, size_bytes)."""
    if not path.exists():
        raise FoldGuardUsageError(f"File not found: {path}")
    if not path.is_file():
        raise FoldGuardUsageError(f"Expected a file path, got directory or non-file: {path}")
    hasher = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise FoldGuardUsageError(f"Failed to read file '{path}': {exc}") from exc
    return hasher.hexdigest(), size


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize payload to compact, sorted, ASCII-safe canonical JSON UTF-8 bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def compute_receipt_hash(receipt: dict[str, Any]) -> str:
    """Compute SHA-256 over the canonical JSON payload excluding receipt_hash."""
    body = {k: v for k, v in receipt.items() if k != "receipt_hash"}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def format_receipt_pretty(receipt: dict[str, Any]) -> str:
    """Format receipt as pretty-printed, sorted, pure-ASCII JSON with exactly one trailing LF."""
    return json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def _relative_posix_artifact(path: Path) -> dict[str, Any]:
    sha, size = sha256_file(path)
    resolved = path.resolve()
    cwd = Path.cwd().resolve()
    try:
        relpath = resolved.relative_to(cwd).as_posix()
    except ValueError:
        relpath = path.name
    return {
        "relpath": relpath,
        "basename": path.name,
        "sha256": sha,
        "size_bytes": size,
    }


def parse_utc_timestamp(raw_ts: str | None, flag_name: str = "--sealed-at") -> str:
    if raw_ts is None:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw = raw_ts.strip()
    if not raw or ("T" not in raw and "t" not in raw):
        raise FoldGuardUsageError(
            f"Invalid {flag_name} timestamp '{raw_ts}': expected ISO-8601 UTC (e.g. 2026-12-20T00:00:00Z)."
        )
    normalized = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise FoldGuardUsageError(
            f"Invalid {flag_name} timestamp '{raw_ts}': {exc}"
        ) from exc
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        raise FoldGuardUsageError(
            f"{flag_name} timestamp must be in UTC (Z or +00:00), got '{raw_ts}'."
        )
    if dt.microsecond:
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_run_metadata(run_meta_path: Path | None) -> dict[str, Any]:
    declared: dict[str, Any] = {k: NOT_DECLARED for k in RUN_META_KEYS}
    if run_meta_path is None:
        return declared

    raw = load_structured(run_meta_path)
    if not isinstance(raw, dict):
        raise FoldGuardUsageError(
            f"--run-meta file '{run_meta_path}' must contain a JSON/YAML object."
        )

    for key in ("model_version", "weights_sha256"):
        val = raw.get(key)
        if val is None:
            continue
        if not isinstance(val, str) or not val.strip():
            raise FoldGuardUsageError(
                f"--run-meta field '{key}' must be a non-empty string when declared."
            )
        declared[key] = val

    seed_val = raw.get("seed")
    if seed_val is not None:
        if isinstance(seed_val, bool):
            raise FoldGuardUsageError("--run-meta field 'seed' cannot be a boolean.")
        if isinstance(seed_val, int):
            declared["seed"] = seed_val
        elif isinstance(seed_val, str) and seed_val.strip():
            declared["seed"] = seed_val
        elif (
            isinstance(seed_val, list)
            and seed_val
            and all(isinstance(v, int) and not isinstance(v, bool) for v in seed_val)
        ):
            declared["seed"] = list(seed_val)
        else:
            raise FoldGuardUsageError(
                "--run-meta field 'seed' must be an integer, non-empty string, or non-empty list of integers."
            )

    flags_val = raw.get("flags")
    if flags_val is not None:
        if isinstance(flags_val, str) and flags_val.strip():
            declared["flags"] = flags_val
        elif isinstance(flags_val, list) and all(isinstance(v, str) for v in flags_val):
            declared["flags"] = list(flags_val)
        elif isinstance(flags_val, dict):
            declared["flags"] = dict(flags_val)
        else:
            raise FoldGuardUsageError(
                "--run-meta field 'flags' must be a non-empty string, list of strings, or object."
            )

    return declared


def _derive_rule_statuses(
    resolved_model: str,
    input_path: Path,
    input_data: Any,
    findings: list[Any],
    no_path_check: bool,
) -> dict[str, str]:
    """Derive exactly one status per rule in RULE_REGISTRY."""
    by_rule: dict[str, set[Severity]] = {}
    for f in findings:
        by_rule.setdefault(f.rule_id, set()).add(f.severity)

    suffix = input_path.suffix.lower()
    is_fasta = suffix in {".fa", ".fasta", ".faa"}
    is_dict = isinstance(input_data, dict)

    statuses: dict[str, str] = {}
    for rule_id in sorted(RULE_REGISTRY.keys()):
        target_model = PREFLIGHT_RULE_MODEL.get(rule_id)
        if target_model is None or target_model != resolved_model:
            statuses[rule_id] = "NOT_APPLICABLE"
            continue

        sevs = by_rule.get(rule_id, set())
        if Severity.ERROR in sevs:
            statuses[rule_id] = "FAIL"
            continue
        if Severity.WARN in sevs:
            statuses[rule_id] = "WARN"
            continue

        # Determine whether this applicable rule was skipped for this input/flag combination.
        skipped = False
        if resolved_model == "af3":
            has_runtime = is_dict and any(k in input_data for k in ("runtime", "env", "cli_args"))
            is_pure_manifest = is_dict and ("sequences" not in input_data) and has_runtime
            if is_pure_manifest and rule_id in {"FG-PRE-AF3-001", "FG-PRE-AF3-002", "FG-PRE-AF3-003"}:
                skipped = True
            elif (not has_runtime) and rule_id == "FG-PRE-AF3-004":
                skipped = True
            elif no_path_check and rule_id == "FG-PRE-AF3-003":
                skipped = True
            elif no_path_check and rule_id == "FG-PRE-AF3-002" and is_dict and input_data.get("userCCDPath") is not None:
                skipped = True
        elif resolved_model == "boltz2":
            if is_fasta and rule_id == "FG-PRE-BOLTZ-002":
                skipped = True
            elif no_path_check and rule_id == "FG-PRE-BOLTZ-001":
                skipped = True
        elif resolved_model == "chai":
            if is_fasta and rule_id == "FG-PRE-CHAI-002":
                skipped = True
            elif (not is_fasta) and rule_id == "FG-PRE-CHAI-001":
                skipped = True

        statuses[rule_id] = "NOT_CHECKED" if skipped else "PASS"

    return statuses


def run_seal(
    input_path: Path,
    out_path: Path,
    output_path: Path | None = None,
    run_meta_path: Path | None = None,
    model: str = "auto",
    no_path_check: bool = False,
    sealed_at: str | None = None,
    campaign_path: Path | None = None,
    run_id: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Run preflight, hash raw artifact bytes, and write a canonical-hashed receipt JSON (v1 or v2)."""
    if model not in SUPPORTED_MODELS:
        raise FoldGuardUsageError(
            f"Unsupported --model '{model}'. Choose from: {', '.join(SUPPORTED_MODELS)}."
        )
    if (campaign_path is None) != (run_id is None):
        raise FoldGuardUsageError(
            "--campaign and --run-id must be provided together."
        )

    sealed_at_utc = parse_utc_timestamp(sealed_at, flag_name="--sealed-at")

    # Validate and hash all declared files before writing anything.
    input_artifact = _relative_posix_artifact(input_path)
    output_artifact = _relative_posix_artifact(output_path) if output_path is not None else None
    run_meta_artifact = _relative_posix_artifact(run_meta_path) if run_meta_path is not None else None
    run_metadata = _load_run_metadata(run_meta_path)

    campaign_obj: dict[str, Any] | None = None
    campaign_block: dict[str, str] | None = None
    if campaign_path is not None and run_id is not None:
        from foldguard.campaign import load_and_validate_campaign

        campaign_obj, c_errors = load_and_validate_campaign(campaign_path)
        if campaign_obj is None:
            raise FoldGuardUsageError("Invalid --campaign file: " + "; ".join(c_errors))
        planned_map = {r["run_id"]: r for r in campaign_obj["plan"]["planned_runs"]}
        if run_id not in planned_map:
            raise FoldGuardUsageError(
                f"--run-id '{run_id}' is not registered in campaign '{campaign_path}'."
            )
        expected_sha = planned_map[run_id]["input_sha256"]
        actual_sha = input_artifact["sha256"]
        if actual_sha != expected_sha:
            raise FoldGuardUsageError(
                f"Input SHA-256 mismatch for run '{run_id}': "
                f"plan expects {expected_sha}, got {actual_sha}."
            )
        campaign_block = {
            "campaign_id": campaign_obj["campaign_id"],
            "run_id": run_id,
        }

    # Run the exact existing preflight validator.
    report = run_preflight(
        input_path=input_path,
        model=model,
        no_path_check=no_path_check,
        strict=False,
    )

    if campaign_obj is not None:
        planned_model = campaign_obj["plan"]["model"]
        if report.detected_mode != planned_model:
            raise FoldGuardUsageError(
                f"Model mismatch for campaign '{campaign_path}': "
                f"plan expects '{planned_model}', resolved input model is '{report.detected_mode}'."
            )

    input_data: Any = None
    if input_path.suffix.lower() in {".json", ".yaml", ".yml"}:
        input_data = load_structured(input_path)

    rules = _derive_rule_statuses(
        resolved_model=report.detected_mode,
        input_path=input_path,
        input_data=input_data,
        findings=report.findings,
        no_path_check=no_path_check,
    )

    summary = {
        "pass": sum(1 for v in rules.values() if v == "PASS"),
        "warn": sum(1 for v in rules.values() if v == "WARN"),
        "fail": sum(1 for v in rules.values() if v == "FAIL"),
        "not_checked": sum(1 for v in rules.values() if v == "NOT_CHECKED"),
        "not_applicable": sum(1 for v in rules.values() if v == "NOT_APPLICABLE"),
    }

    preflight_status = "FAIL" if summary["fail"] > 0 else ("WARN" if summary["warn"] > 0 else "PASS")

    receipt: dict[str, Any] = {
        "receipt_version": 2 if campaign_block is not None else 1,
        "model": report.detected_mode,
        "artifacts": {
            "input": input_artifact,
            "output": output_artifact,
            "run_meta": run_meta_artifact,
        },
        "preflight": {
            "status": preflight_status,
            "no_path_check": bool(no_path_check),
            "summary": summary,
            "rules": rules,
            "findings": [f.to_dict() for f in report.findings],
        },
        "run_metadata": run_metadata,
        "environment": {
            "foldguard_version": __version__,
            "python_version": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}".strip(),
            "sealed_at_utc": sealed_at_utc,
        },
    }
    if campaign_block is not None:
        receipt["campaign"] = campaign_block
    receipt["receipt_hash"] = compute_receipt_hash(receipt)

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(format_receipt_pretty(receipt).encode("utf-8"))
    except OSError as exc:
        raise FoldGuardUsageError(f"Failed to write receipt '{out_path}': {exc}") from exc

    exit_code = 1 if summary["fail"] > 0 else 0
    return receipt, exit_code


def render_seal_summary(receipt: dict[str, Any], out_path: Path) -> str:
    """Render a concise pure-ASCII stdout summary after sealing."""
    pf = receipt["preflight"]
    s = pf["summary"]
    lines = [
        f"SEALED | Preflight: {pf['status']} | Model: {receipt['model']} | Receipt: {out_path}",
        f"  receipt_hash : {receipt['receipt_hash']}",
        (
            f"  rules        : pass={s['pass']} warn={s['warn']} fail={s['fail']} "
            f"not_checked={s['not_checked']} not_applicable={s['not_applicable']}"
        ),
        f"  input_sha256 : {receipt['artifacts']['input']['sha256']} ({receipt['artifacts']['input']['relpath']})",
    ]
    if receipt["artifacts"]["output"] is not None:
        out_art = receipt["artifacts"]["output"]
        lines.append(f"  output_sha256: {out_art['sha256']} ({out_art['relpath']})")
    if receipt["artifacts"]["run_meta"] is not None:
        meta_art = receipt["artifacts"]["run_meta"]
        lines.append(f"  meta_sha256  : {meta_art['sha256']} ({meta_art['relpath']})")
    if "campaign" in receipt:
        c = receipt["campaign"]
        lines.append(f"  campaign     : {c['campaign_id']} (run_id={c['run_id']})")
    return "\n".join(lines)
