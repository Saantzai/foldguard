"""8-command CLI entry point (`preflight`, `diff`, `seal`, `verify`, `badge`, `campaign`, `attest`, `verify-bundle`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from foldguard import __version__
from foldguard.attest import (
    DEFAULT_GITHUB_OIDC_ISSUER,
    render_attest_result,
    render_bundle_verify,
    run_attest,
    verify_bundle,
)
from foldguard.badge import BADGE_FORMATS, run_badge
from foldguard.campaign import (
    render_campaign_init,
    render_campaign_verify,
    run_campaign_init,
    verify_campaign,
)
from foldguard.diff import SUPPORTED_MODES, run_diff
from foldguard.models import FoldGuardUsageError
from foldguard.preflight import SUPPORTED_MODELS, run_preflight
from foldguard.render import SUPPORTED_FORMATS, render_report
from foldguard.seal import render_seal_summary, run_seal
from foldguard.verify import render_verify_result, verify_receipt


def build_parser() -> argparse.ArgumentParser:
    """Build the FoldGuard argparse CLI parser."""
    parser = argparse.ArgumentParser(
        prog="foldguard",
        description=(
            "CPU-only input preflight validator, numerical/version-regression diff harness, "
            "and hash-based run receipt tool for biomolecular folding & protein-design models."
        ),
    )
    parser.add_argument("--version", action="version", version=f"foldguard {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # Command 1: preflight
    p_pre = sub.add_parser(
        "preflight",
        help="Validate model input files, manifests, and CLI flags before allocating GPU time.",
    )
    p_pre.add_argument("input_file", type=Path, help="Path to JSON, YAML, or FASTA input file.")
    p_pre.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default="auto",
        help="Target model validator (default: auto).",
    )
    p_pre.add_argument(
        "--format",
        choices=SUPPORTED_FORMATS,
        default="table",
        help="Report output format (default: table).",
    )
    p_pre.add_argument("--out", type=Path, default=None, help="Optional file path to write report.")
    p_pre.add_argument(
        "--strict",
        action="store_true",
        help="Treat WARN findings as non-zero exit (exit code 1).",
    )
    p_pre.add_argument(
        "--no-path-check",
        action="store_true",
        help="Skip local filesystem existence checks for referenced MSA/template/CCD paths.",
    )

    # Command 2: diff
    p_diff = sub.add_parser(
        "diff",
        help="Compare two prediction/confidence/embedding/structure outputs on CPU.",
    )
    p_diff.add_argument("run_a_output", type=Path, help="Baseline run output path.")
    p_diff.add_argument("run_b_output", type=Path, help="Candidate run output path.")
    p_diff.add_argument(
        "--tol",
        type=float,
        default=None,
        help="Numeric tolerance override for the active regression check.",
    )
    p_diff.add_argument(
        "--mode",
        choices=SUPPORTED_MODES,
        default="auto",
        help="Diff mode (default: auto).",
    )
    p_diff.add_argument(
        "--format",
        choices=SUPPORTED_FORMATS,
        default="table",
        help="Report output format (default: table).",
    )
    p_diff.add_argument("--out", type=Path, default=None, help="Optional file path to write report.")
    p_diff.add_argument(
        "--strict",
        action="store_true",
        help="Treat WARN findings as non-zero exit (exit code 1).",
    )

    # Command 3: seal
    p_seal = sub.add_parser(
        "seal",
        help="Run preflight, hash raw artifact bytes, and write a SHA-256 run receipt JSON.",
    )
    p_seal.add_argument(
        "--input",
        dest="input_file",
        type=Path,
        required=True,
        help="Path to model input file (JSON, YAML, or FASTA).",
    )
    p_seal.add_argument(
        "--output",
        dest="output_file",
        type=Path,
        default=None,
        help="Optional path to model output artifact to hash into the receipt.",
    )
    p_seal.add_argument(
        "--run-meta",
        dest="run_meta_file",
        type=Path,
        default=None,
        help="Optional JSON/YAML file declaring model_version, weights_sha256, seed, flags.",
    )
    p_seal.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default="auto",
        help="Target model validator (default: auto).",
    )
    p_seal.add_argument(
        "--no-path-check",
        action="store_true",
        help="Skip local filesystem existence checks for referenced MSA/template/CCD paths.",
    )
    p_seal.add_argument(
        "--sealed-at",
        dest="sealed_at",
        type=str,
        default=None,
        help="Override sealed_at_utc timestamp (ISO-8601 UTC, e.g. 2026-12-20T00:00:00Z).",
    )
    p_seal.add_argument(
        "--campaign",
        dest="campaign_file",
        type=Path,
        default=None,
        help="Optional pre-registered campaign.json path (emits receipt_version 2).",
    )
    p_seal.add_argument(
        "--run-id",
        dest="run_id",
        type=str,
        default=None,
        help="Planned run_id inside --campaign (required when --campaign is passed).",
    )
    p_seal.add_argument(
        "--out",
        dest="out_file",
        type=Path,
        required=True,
        help="Destination path for the written receipt JSON.",
    )

    # Command 4: verify
    p_verify = sub.add_parser(
        "verify",
        help="Verify a receipt's JSON schema, receipt_hash, and any passed artifact files.",
    )
    p_verify.add_argument("receipt_file", type=Path, help="Path to receipt JSON file.")
    p_verify.add_argument(
        "--input",
        dest="input_file",
        type=Path,
        default=None,
        help="Input file to re-hash and compare with the receipt.",
    )
    p_verify.add_argument(
        "--output",
        dest="output_file",
        type=Path,
        default=None,
        help="Output file to re-hash and compare with the receipt.",
    )
    p_verify.add_argument(
        "--run-meta",
        dest="run_meta_file",
        type=Path,
        default=None,
        help="Run metadata file to re-hash and compare with the receipt.",
    )
    p_verify.add_argument(
        "--strict",
        action="store_true",
        help="Treat WARN preflight rules in the receipt as findings (exit code 3).",
    )
    p_verify.add_argument(
        "--require-meta",
        action="store_true",
        help="Return exit code 2 (INCOMPLETE) if model_version, weights_sha256, or seed is NOT_DECLARED.",
    )

    # Command 5: badge
    p_badge = sub.add_parser(
        "badge",
        help="Verify a receipt and emit a static shields.io badge in Markdown or JSON (offline).",
    )
    p_badge.add_argument("receipt_file", type=Path, help="Path to receipt JSON file.")
    p_badge.add_argument(
        "--input",
        dest="input_file",
        type=Path,
        default=None,
        help="Input file to re-hash and compare with the receipt.",
    )
    p_badge.add_argument(
        "--output",
        dest="output_file",
        type=Path,
        default=None,
        help="Output file to re-hash and compare with the receipt.",
    )
    p_badge.add_argument(
        "--run-meta",
        dest="run_meta_file",
        type=Path,
        default=None,
        help="Run metadata file to re-hash and compare with the receipt.",
    )
    p_badge.add_argument(
        "--strict",
        action="store_true",
        help="Treat WARN preflight rules in the receipt as findings.",
    )
    p_badge.add_argument(
        "--require-meta",
        action="store_true",
        help="Report INCOMPLETE if model_version, weights_sha256, or seed is NOT_DECLARED.",
    )
    p_badge.add_argument(
        "--format",
        choices=BADGE_FORMATS,
        default="md",
        help="Badge output format: md or json (default: md).",
    )

    # Command 6: campaign (init, verify)
    p_camp = sub.add_parser(
        "campaign",
        help="Pre-register a campaign plan and verify receipt completeness against it.",
    )
    camp_sub = p_camp.add_subparsers(dest="campaign_command", required=True)

    p_cinit = camp_sub.add_parser(
        "init",
        help="Validate a campaign plan JSON and write campaign.json with canonical campaign_id.",
    )
    p_cinit.add_argument(
        "--plan",
        dest="plan_file",
        type=Path,
        required=True,
        help="Path to user-written campaign plan JSON.",
    )
    p_cinit.add_argument(
        "--out",
        dest="out_file",
        type=Path,
        required=True,
        help="Destination path for campaign.json.",
    )
    p_cinit.add_argument(
        "--created-at",
        dest="created_at",
        type=str,
        default=None,
        help="Override created_at_utc timestamp (ISO-8601 UTC, e.g. 2026-12-20T00:00:00Z).",
    )

    p_cver = camp_sub.add_parser(
        "verify",
        help="Verify all receipts in a directory against a pre-registered campaign.json.",
    )
    p_cver.add_argument("campaign_file", type=Path, help="Path to campaign.json.")
    p_cver.add_argument(
        "--receipts",
        dest="receipts_dir",
        type=Path,
        required=True,
        help="Directory containing sealed receipt JSON files.",
    )
    p_cver.add_argument(
        "--require-meta",
        action="store_true",
        help="Return exit code 2 (INCOMPLETE) if any planned run has NOT_DECLARED model_version, weights_sha256, or seed.",
    )
    p_cver.add_argument(
        "--require-outputs",
        action="store_true",
        help="Return exit code 2 (INCOMPLETE) if any planned run was sealed without --output.",
    )

    # Command 7: attest (CI-only Sigstore keyless bundle generation; requires foldguard[attest])
    p_att = sub.add_parser(
        "attest",
        help="Create a keyless Sigstore bundle in GitHub Actions CI for any file (requires foldguard[attest]).",
    )
    p_att.add_argument("target_file", type=Path, help="Path to receipt.json, campaign.json, or any file.")
    p_att.add_argument(
        "--bundle",
        dest="bundle_file",
        type=Path,
        required=True,
        help="Destination path for the written Sigstore bundle (.sigstore.json).",
    )

    # Command 8: verify-bundle (exact workflow identity only; requires foldguard[attest])
    p_vb = sub.add_parser(
        "verify-bundle",
        help="Verify a Sigstore bundle against an exact OIDC workflow identity (requires foldguard[attest]).",
    )
    p_vb.add_argument("target_file", type=Path, help="Path to receipt.json, campaign.json, or any file.")
    p_vb.add_argument(
        "--bundle",
        dest="bundle_file",
        type=Path,
        required=True,
        help="Path to the Sigstore bundle JSON file.",
    )
    p_vb.add_argument(
        "--cert-identity",
        dest="cert_identity",
        type=str,
        required=True,
        help="Exact expected OIDC certificate identity (no regex matching).",
    )
    p_vb.add_argument(
        "--cert-oidc-issuer",
        dest="cert_oidc_issuer",
        type=str,
        default=DEFAULT_GITHUB_OIDC_ISSUER,
        help=f"Expected OIDC issuer URL (default: {DEFAULT_GITHUB_OIDC_ISSUER}).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run FoldGuard CLI and return deterministic exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        if args.command == "preflight":
            report = run_preflight(
                input_path=args.input_file,
                model=args.model,
                no_path_check=args.no_path_check,
                strict=args.strict,
            )
            rendered = render_report(report, args.format)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(rendered + "\n", encoding="utf-8")
                print(
                    f"FoldGuard {report.command}: {report.status} "
                    f"({report.summary['errors']} error(s), {report.summary['warnings']} warning(s)) "
                    f"-> wrote {args.out}"
                )
            else:
                print(rendered)
            return report.exit_code(strict=args.strict)

        if args.command == "diff":
            if args.tol is not None and args.tol < 0:
                raise FoldGuardUsageError("--tol must be non-negative.")
            report = run_diff(
                path_a=args.run_a_output,
                path_b=args.run_b_output,
                tol=args.tol,
                mode=args.mode,
                strict=args.strict,
            )
            rendered = render_report(report, args.format)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(rendered + "\n", encoding="utf-8")
                print(
                    f"FoldGuard {report.command}: {report.status} "
                    f"({report.summary['errors']} error(s), {report.summary['warnings']} warning(s)) "
                    f"-> wrote {args.out}"
                )
            else:
                print(rendered)
            return report.exit_code(strict=args.strict)

        if args.command == "seal":
            receipt, rc = run_seal(
                input_path=args.input_file,
                out_path=args.out_file,
                output_path=args.output_file,
                run_meta_path=args.run_meta_file,
                model=args.model,
                no_path_check=args.no_path_check,
                sealed_at=args.sealed_at,
                campaign_path=args.campaign_file,
                run_id=args.run_id,
            )
            print(render_seal_summary(receipt, args.out_file))
            return rc

        if args.command == "verify":
            result = verify_receipt(
                receipt_path=args.receipt_file,
                input_path=args.input_file,
                output_path=args.output_file,
                run_meta_path=args.run_meta_file,
                strict=args.strict,
                require_meta=args.require_meta,
            )
            print(render_verify_result(result))
            return result.exit_code

        if args.command == "badge":
            output = run_badge(
                receipt_path=args.receipt_file,
                input_path=args.input_file,
                output_path=args.output_file,
                run_meta_path=args.run_meta_file,
                strict=args.strict,
                require_meta=args.require_meta,
                fmt=args.format,
            )
            print(output)
            return 0

        if args.command == "campaign":
            if args.campaign_command == "init":
                campaign = run_campaign_init(
                    plan_path=args.plan_file,
                    out_path=args.out_file,
                    created_at=args.created_at,
                )
                print(render_campaign_init(campaign, args.out_file))
                return 0
            if args.campaign_command == "verify":
                result = verify_campaign(
                    campaign_path=args.campaign_file,
                    receipts_dir=args.receipts_dir,
                    require_meta=args.require_meta,
                    require_outputs=args.require_outputs,
                )
                print(render_campaign_verify(result))
                return result.exit_code
            raise FoldGuardUsageError(f"Unknown campaign command: {args.campaign_command}")

        if args.command == "attest":
            result = run_attest(
                file_path=args.target_file,
                bundle_path=args.bundle_file,
            )
            print(render_attest_result(result))
            return 0

        if args.command == "verify-bundle":
            result = verify_bundle(
                file_path=args.target_file,
                bundle_path=args.bundle_file,
                cert_identity=args.cert_identity,
                cert_oidc_issuer=args.cert_oidc_issuer,
            )
            print(render_bundle_verify(result))
            return result.exit_code

        raise FoldGuardUsageError(f"Unknown command: {args.command}")

    except FoldGuardUsageError as exc:
        print(f"FoldGuard ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
