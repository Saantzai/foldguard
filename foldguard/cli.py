"""2-command CLI entry point (`foldguard preflight` & `foldguard diff`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from foldguard import __version__
from foldguard.diff import SUPPORTED_MODES, run_diff
from foldguard.models import FoldGuardUsageError
from foldguard.preflight import SUPPORTED_MODELS, run_preflight
from foldguard.render import SUPPORTED_FORMATS, render_report


def build_parser() -> argparse.ArgumentParser:
    """Build the FoldGuard argparse CLI parser."""
    parser = argparse.ArgumentParser(
        prog="foldguard",
        description=(
            "CPU-only input preflight validator and numerical/version-regression diff harness "
            "for biomolecular folding & protein-design models."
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run FoldGuard CLI and return deterministic exit code (0=pass, 1=fail, 2=usage/IO error)."""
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
        elif args.command == "diff":
            if args.tol is not None and args.tol < 0:
                raise FoldGuardUsageError("--tol must be non-negative.")
            report = run_diff(
                path_a=args.run_a_output,
                path_b=args.run_b_output,
                tol=args.tol,
                mode=args.mode,
                strict=args.strict,
            )
        else:
            raise FoldGuardUsageError(f"Unknown command: {args.command}")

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

    except FoldGuardUsageError as exc:
        print(f"FoldGuard ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
