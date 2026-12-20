"""Pre-registered campaign manifests and completeness verification (`foldguard campaign`)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from foldguard.models import FoldGuardUsageError
from foldguard.parsers import load_structured
from foldguard.seal import (
    NOT_DECLARED,
    canonical_json_bytes,
    compute_receipt_hash,
    format_receipt_pretty,
    parse_utc_timestamp,
)

EXIT_COMPLETE = 0
EXIT_MISMATCH = 1
EXIT_INCOMPLETE = 2
EXIT_EXTRA = 3


def _load_validator(schema_filename: str) -> Draft202012Validator:
    raw = (
        resources.files("foldguard.schemas")
        .joinpath(schema_filename)
        .read_text(encoding="utf-8")
    )
    return Draft202012Validator(json.loads(raw))


_PLAN_VALIDATOR = _load_validator("campaign_plan_v1.json")
_CAMPAIGN_VALIDATOR = _load_validator("campaign_v1.json")
_RECEIPT_V1_VALIDATOR = _load_validator("receipt_v1.json")
_RECEIPT_V2_VALIDATOR = _load_validator("receipt_v2.json")


def compute_campaign_id(plan: dict[str, Any]) -> str:
    """Compute SHA-256 of the compact canonical campaign plan."""
    return hashlib.sha256(canonical_json_bytes(plan)).hexdigest()


def validate_campaign_plan(plan: Any) -> list[str]:
    """Validate a campaign plan object against campaign_plan_v1.json and unique run_id rules."""
    if not isinstance(plan, dict):
        return ["plan top-level value must be a JSON object"]

    errors: list[str] = []
    for err in sorted(_PLAN_VALIDATOR.iter_errors(plan), key=lambda e: [str(p) for p in e.path]):
        loc = "$." + ".".join(str(p) for p in err.path) if err.path else "$"
        errors.append(f"plan schema error at {loc}: {err.message}")

    planned_runs = plan.get("planned_runs")
    if isinstance(planned_runs, list):
        seen_ids: set[str] = set()
        dups: list[str] = []
        for idx, item in enumerate(planned_runs):
            if isinstance(item, dict):
                rid = item.get("run_id")
                if isinstance(rid, str):
                    if rid in seen_ids and rid not in dups:
                        dups.append(rid)
                    seen_ids.add(rid)
                seed = item.get("seed")
                if isinstance(seed, bool):
                    errors.append(f"plan schema error at $.planned_runs[{idx}].seed: boolean is not allowed")
        if dups:
            errors.append(f"duplicate run_id values in planned_runs: {', '.join(dups)}")

    return errors


def load_and_validate_campaign(campaign_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Load campaign.json and validate schema, unique run_ids, and campaign_id integrity."""
    if not campaign_path.exists() or not campaign_path.is_file():
        return None, [f"campaign file not found: {campaign_path}"]

    try:
        campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"invalid campaign JSON: {exc}"]

    if not isinstance(campaign, dict):
        return None, ["campaign schema error: top-level value must be a JSON object"]

    errors: list[str] = []
    for err in sorted(_CAMPAIGN_VALIDATOR.iter_errors(campaign), key=lambda e: [str(p) for p in e.path]):
        loc = "$." + ".".join(str(p) for p in err.path) if err.path else "$"
        errors.append(f"campaign schema error at {loc}: {err.message}")

    if errors:
        return None, errors

    plan_errors = validate_campaign_plan(campaign["plan"])
    if plan_errors:
        return None, plan_errors

    recomputed = compute_campaign_id(campaign["plan"])
    if recomputed != campaign["campaign_id"]:
        return None, [
            f"campaign_id mismatch: recorded={campaign['campaign_id']}, recomputed={recomputed}"
        ]

    return campaign, []


def run_campaign_init(
    plan_path: Path,
    out_path: Path,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Validate a plan file, compute campaign_id, and write campaign.json with LF bytes."""
    created_at_utc = parse_utc_timestamp(created_at, flag_name="--created-at")
    plan = load_structured(plan_path)
    errors = validate_campaign_plan(plan)
    if errors:
        raise FoldGuardUsageError("Invalid campaign plan: " + "; ".join(errors))

    campaign_id = compute_campaign_id(plan)
    campaign: dict[str, Any] = {
        "campaign_version": 1,
        "campaign_id": campaign_id,
        "plan": plan,
        "created_at_utc": created_at_utc,
    }

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(format_receipt_pretty(campaign).encode("utf-8"))
    except OSError as exc:
        raise FoldGuardUsageError(f"Failed to write campaign '{out_path}': {exc}") from exc

    return campaign


def render_campaign_init(campaign: dict[str, Any], out_path: Path) -> str:
    """Render concise pure-ASCII stdout summary after campaign init."""
    plan = campaign["plan"]
    return "\n".join(
        [
            f"CAMPAIGN INITIALIZED | Name: {plan['campaign_name']} | Model: {plan['model']} | Out: {out_path}",
            f"  campaign_id  : {campaign['campaign_id']}",
            f"  planned_runs : {len(plan['planned_runs'])}",
            f"  created_at   : {campaign['created_at_utc']}",
        ]
    )


def _seed_matches_plan(declared_seed: Any, planned_seed: Any) -> bool:
    """Strict type-and-value comparison for declared seed vs planned seed."""
    return type(declared_seed) is type(planned_seed) and declared_seed == planned_seed


@dataclass
class CampaignVerifyResult:
    """Structured outcome of `foldguard campaign verify`."""

    exit_code: int
    status: str
    campaign_path: str
    campaign_id: str | None = None
    planned_count: int = 0
    matched_count: int = 0
    missing_runs: list[str] = field(default_factory=list)
    mismatched_runs: list[str] = field(default_factory=list)
    extra_runs: list[str] = field(default_factory=list)
    unverified_settings: dict[str, list[str]] = field(default_factory=dict)
    missing_outputs: list[str] = field(default_factory=list)
    other_files: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)


def verify_campaign(
    campaign_path: Path,
    receipts_dir: Path,
    require_meta: bool = False,
    require_outputs: bool = False,
) -> CampaignVerifyResult:
    """Verify all receipts in a directory against a pre-registered campaign.json.

    Exit code precedence: 2 (INCOMPLETE) > 1 (MISMATCH) > 3 (EXTRA) > 0 (COMPLETE).

    Non-v2 .json file policy in --receipts:
      - campaign.json itself (same path or valid campaign_v1 matching campaign_id):
        listed under other_files and skipped (does not change exit code).
      - v1 receipt (receipt_version == 1): valid v1 receipt counts as EXTRA (3)
        (tampered/invalid v1 receipt counts as MISMATCH (1)).
      - Unrelated valid JSON without receipt_version: listed under other_files
        and skipped (does not change exit code).
      - Corrupt/unparseable JSON or unknown receipt_version: counts as MISMATCH (1).
    """
    cpath_str = str(campaign_path)
    campaign, c_errors = load_and_validate_campaign(campaign_path)
    if campaign is None:
        return CampaignVerifyResult(
            exit_code=EXIT_INCOMPLETE,
            status="INCOMPLETE",
            campaign_path=cpath_str,
            details=c_errors,
        )

    if not receipts_dir.exists() or not receipts_dir.is_dir():
        return CampaignVerifyResult(
            exit_code=EXIT_INCOMPLETE,
            status="INCOMPLETE",
            campaign_path=cpath_str,
            campaign_id=campaign["campaign_id"],
            planned_count=len(campaign["plan"]["planned_runs"]),
            details=[f"receipts directory not found: {receipts_dir}"],
        )

    plan: dict[str, Any] = campaign["plan"]
    expected_cid: str = campaign["campaign_id"]
    expected_model: str = plan["model"]
    expected_model_version: str = plan["model_version"]
    expected_weights_sha: str = plan["weights_sha256"]

    planned_runs: dict[str, dict[str, Any]] = {
        r["run_id"]: r for r in plan["planned_runs"]
    }
    planned_order = [r["run_id"] for r in plan["planned_runs"]]

    campaign_resolved = campaign_path.resolve()
    receipt_files = sorted(
        p for p in receipts_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json"
    )

    seen_by_run_id: dict[str, list[str]] = {}
    mismatched_runs: list[str] = []
    extra_runs: list[str] = []
    unverified_settings: dict[str, list[str]] = {}
    missing_outputs: list[str] = []
    other_files: list[str] = []
    details: list[str] = []

    has_incomplete = False
    has_mismatch = False
    has_extra = False
    no_output_runs: list[str] = []
    preflight_fail_runs: list[str] = []

    def _record_mismatch(label: str, reason: str) -> None:
        nonlocal has_mismatch
        has_mismatch = True
        if label not in mismatched_runs:
            mismatched_runs.append(label)
        details.append(f"mismatch ({label}): {reason}")

    def _record_extra(label: str, reason: str) -> None:
        nonlocal has_extra
        has_extra = True
        if label not in extra_runs:
            extra_runs.append(label)
        details.append(f"extra ({label}): {reason}")

    for rfile in receipt_files:
        fname = rfile.name

        # Explicitly recognize campaign.json itself when located inside --receipts.
        if rfile.resolve() == campaign_resolved:
            other_files.append(f"{fname} (campaign manifest itself)")
            details.append(f"other ({fname}): campaign manifest itself, skipped")
            continue

        try:
            data = json.loads(rfile.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            _record_mismatch(fname, f"invalid JSON: {exc}")
            continue

        if not isinstance(data, dict):
            other_files.append(f"{fname} (unrelated JSON)")
            details.append(f"other ({fname}): unrelated JSON (non-object), skipped")
            continue

        # Recognize a copy of this campaign manifest inside --receipts.
        if (
            "receipt_version" not in data
            and data.get("campaign_version") == 1
            and data.get("campaign_id") == expected_cid
            and not list(_CAMPAIGN_VALIDATOR.iter_errors(data))
        ):
            other_files.append(f"{fname} (campaign manifest copy)")
            details.append(f"other ({fname}): campaign manifest copy matching campaign_id, skipped")
            continue

        # Unrelated valid JSON file (no receipt_version key): list explicitly, do not silently skip.
        if "receipt_version" not in data:
            other_files.append(f"{fname} (unrelated JSON)")
            details.append(f"other ({fname}): unrelated JSON file (no receipt_version), skipped")
            continue

        raw_ver = data.get("receipt_version")

        # A v1 receipt (no campaign binding) in a campaign folder counts as EXTRA (3)
        # if intact, or MISMATCH (1) if malformed/tampered.
        if raw_ver == 1 and not isinstance(raw_ver, bool):
            v1_errs = sorted(
                _RECEIPT_V1_VALIDATOR.iter_errors(data),
                key=lambda e: [str(p) for p in e.path],
            )
            if v1_errs:
                first_err = v1_errs[0]
                loc = "$." + ".".join(str(p) for p in first_err.path) if first_err.path else "$"
                _record_mismatch(fname, f"invalid v1 receipt schema at {loc}: {first_err.message}")
                continue
            if compute_receipt_hash(data) != data["receipt_hash"]:
                _record_mismatch(fname, f"v1 receipt in campaign folder has tampered receipt_hash ({fname})")
                continue
            _record_extra(fname, f"receipt_version 1 receipt (not bound to a campaign) in {receipts_dir}")
            continue

        # Best-effort extract run_id so tampered receipts for planned runs classify as MISMATCH (1)
        # rather than masking the run as missing (2).
        raw_campaign_blk = data.get("campaign")
        raw_run_id = (
            raw_campaign_blk.get("run_id")
            if isinstance(raw_campaign_blk, dict) and isinstance(raw_campaign_blk.get("run_id"), str)
            else None
        )
        if raw_run_id:
            seen_by_run_id.setdefault(raw_run_id, []).append(fname)

        schema_errs = sorted(
            _RECEIPT_V2_VALIDATOR.iter_errors(data),
            key=lambda e: [str(p) for p in e.path],
        )
        if schema_errs:
            first_err = schema_errs[0]
            loc = "$." + ".".join(str(p) for p in first_err.path) if first_err.path else "$"
            label = raw_run_id or fname
            _record_mismatch(label, f"receipt_v2 schema error at {loc}: {first_err.message} ({fname})")
            continue

        run_id: str = data["campaign"]["run_id"]
        rec_cid: str = data["campaign"]["campaign_id"]
        rec_hash: str = data["receipt_hash"]
        recomputed_hash = compute_receipt_hash(data)

        file_mismatched = False
        if recomputed_hash != rec_hash:
            _record_mismatch(
                run_id,
                f"receipt_hash mismatch in {fname} (recorded={rec_hash}, recomputed={recomputed_hash})",
            )
            file_mismatched = True

        if rec_cid != expected_cid:
            _record_mismatch(
                run_id,
                f"campaign_id mismatch in {fname} (expected={expected_cid}, got={rec_cid})",
            )
            file_mismatched = True

        if run_id not in planned_runs:
            _record_extra(run_id, f"run_id not in campaign plan ({fname})")
            continue

        planned_entry = planned_runs[run_id]

        # Enforce input_sha256 against plan.
        planned_sha = planned_entry["input_sha256"]
        actual_input_sha = data["artifacts"]["input"]["sha256"]
        if actual_input_sha != planned_sha:
            _record_mismatch(
                run_id,
                f"input_sha256 mismatch in {fname} (plan={planned_sha}, receipt={actual_input_sha})",
            )
            file_mismatched = True

        # Enforce model against plan.
        actual_model = data["model"]
        if actual_model != expected_model:
            _record_mismatch(
                run_id,
                f"model mismatch in {fname} (plan={expected_model}, receipt={actual_model})",
            )
            file_mismatched = True

        # Enforce run_metadata settings (model_version, weights_sha256, seed) against plan.
        meta = data["run_metadata"]
        unverified_for_run: list[str] = []

        actual_mv = meta.get("model_version", NOT_DECLARED)
        if actual_mv == NOT_DECLARED:
            unverified_for_run.append("model_version")
        elif actual_mv != expected_model_version:
            _record_mismatch(
                run_id,
                f"model_version mismatch in {fname} (plan={expected_model_version}, receipt={actual_mv})",
            )
            file_mismatched = True

        actual_w = meta.get("weights_sha256", NOT_DECLARED)
        if actual_w == NOT_DECLARED:
            unverified_for_run.append("weights_sha256")
        elif actual_w != expected_weights_sha:
            _record_mismatch(
                run_id,
                f"weights_sha256 mismatch in {fname} (plan={expected_weights_sha}, receipt={actual_w})",
            )
            file_mismatched = True

        actual_seed = meta.get("seed", NOT_DECLARED)
        planned_seed = planned_entry["seed"]
        if actual_seed == NOT_DECLARED:
            unverified_for_run.append("seed")
        elif not _seed_matches_plan(actual_seed, planned_seed):
            _record_mismatch(
                run_id,
                f"seed mismatch in {fname} (plan={planned_seed!r}, receipt={actual_seed!r})",
            )
            file_mismatched = True

        if unverified_for_run:
            existing = unverified_settings.setdefault(run_id, [])
            for field_name in unverified_for_run:
                if field_name not in existing:
                    existing.append(field_name)
            if require_meta:
                has_incomplete = True
                details.append(
                    f"incomplete ({run_id}): required metadata NOT_DECLARED "
                    f"({', '.join(unverified_for_run)}) (--require-meta)"
                )

        if data["artifacts"].get("output") is None:
            no_output_runs.append(run_id)
            if require_outputs:
                has_incomplete = True
                if run_id not in missing_outputs:
                    missing_outputs.append(run_id)
                details.append(
                    f"incomplete ({run_id}): sealed without --output (--require-outputs)"
                )

        if not file_mismatched and data["preflight"]["status"] == "FAIL":
            preflight_fail_runs.append(run_id)

    # Check duplicate receipts for the same run_id.
    for rid, files in sorted(seen_by_run_id.items()):
        if len(files) > 1:
            _record_extra(rid, f"duplicate receipts for run_id ({', '.join(files)})")

    # Check missing planned runs.
    missing_runs = [rid for rid in planned_order if rid not in seen_by_run_id]
    if missing_runs:
        has_incomplete = True
    for rid in missing_runs:
        details.append(f"missing ({rid}): no receipt found in {receipts_dir}")

    matched_count = sum(
        1
        for rid in planned_order
        if rid in seen_by_run_id
        and len(seen_by_run_id[rid]) == 1
        and rid not in mismatched_runs
        and (not require_meta or rid not in unverified_settings)
        and (not require_outputs or rid not in missing_outputs)
    )

    if no_output_runs and not require_outputs:
        details.append(
            f"note: sealed without --output (crashed/input-only runs): {', '.join(sorted(set(no_output_runs)))}"
        )
    if preflight_fail_runs:
        details.append(
            f"note: receipts with preflight FAIL recorded: {', '.join(sorted(set(preflight_fail_runs)))}"
        )

    # Strict exit-code precedence: 2 > 1 > 3 > 0
    if has_incomplete:
        exit_code, status = EXIT_INCOMPLETE, "INCOMPLETE"
    elif has_mismatch:
        exit_code, status = EXIT_MISMATCH, "MISMATCH"
    elif has_extra:
        exit_code, status = EXIT_EXTRA, "EXTRA"
    else:
        exit_code, status = EXIT_COMPLETE, "COMPLETE"

    return CampaignVerifyResult(
        exit_code=exit_code,
        status=status,
        campaign_path=cpath_str,
        campaign_id=expected_cid,
        planned_count=len(planned_order),
        matched_count=matched_count,
        missing_runs=missing_runs,
        mismatched_runs=mismatched_runs,
        extra_runs=extra_runs,
        unverified_settings=unverified_settings,
        missing_outputs=missing_outputs,
        other_files=other_files,
        details=details,
    )


def render_campaign_verify(result: CampaignVerifyResult) -> str:
    """Render pure-ASCII output listing status, missing/mismatched/extra runs, unverified settings, and other files."""
    lines = [
        (
            f"{result.status} | planned={result.planned_count} matched={result.matched_count} "
            f"missing={len(result.missing_runs)} mismatched={len(result.mismatched_runs)} "
            f"extra={len(result.extra_runs)} | campaign={result.campaign_path}"
        )
    ]
    if result.campaign_id:
        lines.append(f"  campaign_id         : {result.campaign_id}")
    if result.missing_runs:
        lines.append(f"  missing             : {', '.join(result.missing_runs)}")
    if result.mismatched_runs:
        lines.append(f"  mismatched          : {', '.join(result.mismatched_runs)}")
    if result.extra_runs:
        lines.append(f"  extra               : {', '.join(result.extra_runs)}")
    if result.unverified_settings:
        entries = [
            f"{rid} ({', '.join(fields)})"
            for rid, fields in sorted(result.unverified_settings.items())
        ]
        lines.append(f"  unverified settings : {'; '.join(entries)}")
    if result.missing_outputs:
        lines.append(f"  missing outputs     : {', '.join(result.missing_outputs)}")
    if result.other_files:
        lines.append(f"  other files         : {', '.join(result.other_files)}")
    for item in result.details:
        lines.append(f"  - {item}")
    return "\n".join(lines)
