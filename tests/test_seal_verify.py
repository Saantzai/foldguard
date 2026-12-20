"""Tests for v0.2.0 hash-based run receipts (`seal`, `verify`, `badge`)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from foldguard.cli import main
from foldguard.models import RULE_REGISTRY
from foldguard.seal import PREFLIGHT_RULE_MODEL, compute_receipt_hash

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL = REPO_ROOT / "examples" / "real"
SYNTHETIC = REPO_ROOT / "examples" / "synthetic"
FIXED_TS = "2026-12-20T00:00:00Z"


def _seal(
    input_file: Path,
    out_file: Path,
    extra: list[str] | None = None,
) -> int:
    argv = [
        "seal",
        "--input",
        str(input_file),
        "--sealed-at",
        FIXED_TS,
        "--out",
        str(out_file),
    ]
    if extra:
        argv.extend(extra)
    return main(argv)


def test_seal_and_verify_real_af3_passes_and_unchecked_returns_4(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    receipt_path = tmp_path / "af3_receipt.json"

    rc_seal = _seal(af3_in, receipt_path)
    seal_out = capsys.readouterr().out
    assert rc_seal == 0
    assert receipt_path.exists()
    seal_out.encode("cp1252")

    # Verify with --input -> exit 0 (VERIFIED)
    rc_v0 = main(["verify", str(receipt_path), "--input", str(af3_in)])
    v0_out = capsys.readouterr().out
    assert rc_v0 == 0
    assert v0_out.splitlines()[0].startswith("VERIFIED")
    v0_out.encode("cp1252")

    # Verify with no artifact files -> exit 4 (INTACT_UNCHECKED), must NEVER print VERIFIED
    rc_v4 = main(["verify", str(receipt_path)])
    v4_out = capsys.readouterr().out
    assert rc_v4 == 4
    assert v4_out.splitlines()[0].startswith("INTACT_UNCHECKED")
    assert "VERIFIED" not in v4_out.upper()
    v4_out.encode("cp1252")


def test_flipping_one_byte_of_input_returns_1_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    orig = REAL / "af3_kras_g12c_sotorasib.json"
    copy_in = tmp_path / "af3_copy.json"
    raw = orig.read_bytes()
    copy_in.write_bytes(raw)
    receipt_path = tmp_path / "receipt.json"

    assert _seal(copy_in, receipt_path) == 0
    _ = capsys.readouterr()

    # Flip one byte in the sealed input file
    mutated = bytearray(raw)
    mutated[0] ^= 0x01
    copy_in.write_bytes(bytes(mutated))

    rc = main(["verify", str(receipt_path), "--input", str(copy_in)])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.splitlines()[0].startswith("MISMATCH")


def test_editing_receipt_without_updating_hash_returns_1_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    receipt_path = tmp_path / "receipt.json"
    assert _seal(af3_in, receipt_path) == 0
    _ = capsys.readouterr()

    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    data["run_metadata"]["model_version"] = "3.0.4-edited"
    receipt_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    rc = main(["verify", str(receipt_path), "--input", str(af3_in)])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.splitlines()[0].startswith("MISMATCH")
    assert "receipt_hash mismatch" in out


def test_forgery_limit_recomputing_hash_after_metadata_edit_still_verifies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Document trust boundary: anyone holding the files can edit metadata and recompute receipt_hash."""
    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    receipt_path = tmp_path / "receipt.json"
    assert _seal(af3_in, receipt_path) == 0
    _ = capsys.readouterr()

    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    data["run_metadata"]["model_version"] = "forged-9.9.9"
    data["environment"]["os"] = "DifferentOS 99.0"
    data["receipt_hash"] = compute_receipt_hash(data)
    # Also write compact (non-pretty) JSON to prove verify re-parses and re-canonicalises
    receipt_path.write_text(json.dumps(data), encoding="utf-8")

    rc = main(["verify", str(receipt_path), "--input", str(af3_in)])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines()[0].startswith("VERIFIED")


def test_missing_required_field_and_path_traversal_return_2_incomplete(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    receipt_path = tmp_path / "receipt.json"
    assert _seal(af3_in, receipt_path) == 0
    _ = capsys.readouterr()

    # Missing required top-level field
    missing_field = json.loads(receipt_path.read_text(encoding="utf-8"))
    del missing_field["environment"]
    bad_path = tmp_path / "missing_env.json"
    bad_path.write_text(json.dumps(missing_field, indent=2) + "\n", encoding="utf-8")

    rc = main(["verify", str(bad_path), "--input", str(af3_in)])
    out = capsys.readouterr().out
    assert rc == 2
    assert out.splitlines()[0].startswith("INCOMPLETE")
    assert "schema error" in out

    # Path traversal '..' in relpath must be rejected by receipt_v1 schema
    for bad_rel in ("../escape.json", "a/../b.json", "/abs/path.json", "C:/win/path.json"):
        trav = json.loads(receipt_path.read_text(encoding="utf-8"))
        trav["artifacts"]["input"]["relpath"] = bad_rel
        trav["receipt_hash"] = compute_receipt_hash(trav)
        trav_path = tmp_path / "trav.json"
        trav_path.write_text(json.dumps(trav, indent=2) + "\n", encoding="utf-8")
        rc_t = main(["verify", str(trav_path)])
        out_t = capsys.readouterr().out
        assert rc_t == 2, f"Expected schema rejection for relpath={bad_rel!r}, got rc={rc_t}"
        assert "schema error" in out_t


def test_require_meta_and_missing_artifact_file_return_2_incomplete(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    receipt_no_meta = tmp_path / "no_meta.json"
    assert _seal(af3_in, receipt_no_meta) == 0
    _ = capsys.readouterr()

    # --require-meta without --run-meta -> exit 2
    rc_req = main(["verify", str(receipt_no_meta), "--input", str(af3_in), "--require-meta"])
    out_req = capsys.readouterr().out
    assert rc_req == 2
    assert out_req.splitlines()[0].startswith("INCOMPLETE")
    assert "NOT_DECLARED" in out_req

    # Missing artifact file passed to verify -> exit 2 with distinct "artifact file not found:" message
    missing_art = tmp_path / "does_not_exist.json"
    rc_miss = main(["verify", str(receipt_no_meta), "--input", str(missing_art)])
    out_miss = capsys.readouterr().out
    assert rc_miss == 2
    assert f"artifact file not found: {missing_art}" in out_miss
    assert "schema error" not in out_miss

    # Sealing with --run-meta and --output satisfies --require-meta -> exit 0
    run_meta = tmp_path / "run_meta.json"
    run_meta.write_text(
        json.dumps(
            {
                "model_version": "3.0.4",
                "weights_sha256": "a" * 64,
                "seed": [1, 2],
                "flags": ["--flash_attention=true"],
            }
        ),
        encoding="utf-8",
    )
    out_art = tmp_path / "pred.pdb"
    out_art.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n", encoding="utf-8")
    receipt_full = tmp_path / "full.json"
    assert _seal(af3_in, receipt_full, ["--output", str(out_art), "--run-meta", str(run_meta)]) == 0
    _ = capsys.readouterr()

    rc_ok = main(
        [
            "verify",
            str(receipt_full),
            "--input",
            str(af3_in),
            "--output",
            str(out_art),
            "--run-meta",
            str(run_meta),
            "--require-meta",
        ]
    )
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert out_ok.splitlines()[0].startswith("VERIFIED")

    # Passing --output to a receipt where output was null -> exit 1 MISMATCH
    rc_null = main(["verify", str(receipt_no_meta), "--output", str(out_art)])
    out_null = capsys.readouterr().out
    assert rc_null == 1
    assert out_null.splitlines()[0].startswith("MISMATCH")


def test_af3_broken_seal_exits_1_and_verify_returns_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = SYNTHETIC / "af3_broken.json"
    receipt_path = tmp_path / "broken_receipt.json"

    rc_seal = _seal(broken, receipt_path)
    _ = capsys.readouterr()
    assert rc_seal == 1
    assert receipt_path.exists()

    rc_ver = main(["verify", str(receipt_path), "--input", str(broken)])
    out_ver = capsys.readouterr().out
    assert rc_ver == 3
    assert out_ver.splitlines()[0].startswith("INTACT_WITH_FINDINGS")

    # Precedence check: 3 > 4 (no artifact passed on receipt with FAIL still returns 3)
    rc_ver_no_art = main(["verify", str(receipt_path)])
    _ = capsys.readouterr()
    assert rc_ver_no_art == 3


def test_boltz2_affinity_warn_verify_0_and_strict_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    boltz_in = REAL / "boltz2_affinity.yaml"
    receipt_path = tmp_path / "boltz_receipt.json"

    rc_seal = _seal(boltz_in, receipt_path)
    _ = capsys.readouterr()
    assert rc_seal == 0

    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["preflight"]["rules"]["FG-PRE-BOLTZ-002"] == "WARN"
    assert data["preflight"]["rules"]["FG-PRE-BOLTZ-001"] == "PASS"

    rc_def = main(["verify", str(receipt_path), "--input", str(boltz_in)])
    out_def = capsys.readouterr().out
    assert rc_def == 0
    assert out_def.splitlines()[0].startswith("VERIFIED")

    rc_strict = main(["verify", str(receipt_path), "--input", str(boltz_in), "--strict"])
    out_strict = capsys.readouterr().out
    assert rc_strict == 3
    assert out_strict.splitlines()[0].startswith("INTACT_WITH_FINDINGS")


def test_every_rule_in_registry_present_and_no_path_check_marks_not_checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. AF3 raw JSON: AF3-001..003 PASS, AF3-004 NOT_CHECKED, all others (incl. FG-DIFF-*) NOT_APPLICABLE
    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    af3_r = tmp_path / "af3.json"
    assert _seal(af3_in, af3_r) == 0
    _ = capsys.readouterr()
    af3_rules = json.loads(af3_r.read_text(encoding="utf-8"))["preflight"]["rules"]

    assert set(af3_rules.keys()) == set(RULE_REGISTRY.keys())
    assert af3_rules["FG-PRE-AF3-001"] == "PASS"
    assert af3_rules["FG-PRE-AF3-002"] == "PASS"
    assert af3_rules["FG-PRE-AF3-003"] == "PASS"
    assert af3_rules["FG-PRE-AF3-004"] == "NOT_CHECKED"
    for rid, status in af3_rules.items():
        if rid.startswith("FG-DIFF-") or PREFLIGHT_RULE_MODEL.get(rid) != "af3":
            assert status == "NOT_APPLICABLE", f"{rid} should be NOT_APPLICABLE, got {status}"

    # 2. --no-path-check on AF3 marks FG-PRE-AF3-003 as NOT_CHECKED
    af3_npc = tmp_path / "af3_npc.json"
    assert _seal(af3_in, af3_npc, ["--no-path-check"]) == 0
    _ = capsys.readouterr()
    npc_rules = json.loads(af3_npc.read_text(encoding="utf-8"))["preflight"]["rules"]
    assert npc_rules["FG-PRE-AF3-003"] == "NOT_CHECKED"

    # 3. --no-path-check on Boltz-2 FASTA marks FG-PRE-BOLTZ-001 as NOT_CHECKED
    boltz_fa = REAL / "boltz2_prot.fasta"
    boltz_r = tmp_path / "boltz_fa.json"
    assert _seal(boltz_fa, boltz_r, ["--no-path-check"]) == 0
    _ = capsys.readouterr()
    b_rules = json.loads(boltz_r.read_text(encoding="utf-8"))["preflight"]["rules"]
    assert set(b_rules.keys()) == set(RULE_REGISTRY.keys())
    assert b_rules["FG-PRE-BOLTZ-001"] == "NOT_CHECKED"
    assert b_rules["FG-PRE-BOLTZ-002"] == "NOT_CHECKED"


def test_two_seals_with_same_sealed_at_are_byte_identical(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    r1 = tmp_path / "r1.json"
    r2 = tmp_path / "r2.json"

    assert _seal(af3_in, r1) == 0
    assert _seal(af3_in, r2) == 0
    _ = capsys.readouterr()

    b1 = r1.read_bytes()
    b2 = r2.read_bytes()
    assert b1 == b2
    assert b1.endswith(b"\n") and not b1.endswith(b"\n\n")
    assert b"\r\n" not in b1


def test_badge_label_matches_verify_in_all_five_statuses_and_cp1252_safe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    broken_in = SYNTHETIC / "af3_broken.json"

    ok_r = tmp_path / "ok.json"
    broken_r = tmp_path / "broken.json"
    tampered_r = tmp_path / "tampered.json"
    incomplete_r = tmp_path / "incomplete.json"

    assert _seal(af3_in, ok_r) == 0
    assert _seal(broken_in, broken_r) == 1
    _ = capsys.readouterr()

    t_data = json.loads(ok_r.read_text(encoding="utf-8"))
    t_data["run_metadata"]["model_version"] = "edited"
    tampered_r.write_text(json.dumps(t_data, indent=2) + "\n", encoding="utf-8")
    incomplete_r.write_text('{"receipt_version": 1}\n', encoding="utf-8")

    cases = [
        ("VERIFIED", 0, [str(ok_r), "--input", str(af3_in)]),
        ("MISMATCH", 1, [str(tampered_r), "--input", str(af3_in)]),
        ("INCOMPLETE", 2, [str(incomplete_r)]),
        ("INTACT_WITH_FINDINGS", 3, [str(broken_r), "--input", str(broken_in)]),
        ("INTACT_UNCHECKED", 4, [str(ok_r)]),
    ]

    for expected_status, expected_verify_rc, args in cases:
        v_rc = main(["verify", *args])
        v_out = capsys.readouterr().out
        assert v_rc == expected_verify_rc
        assert v_out.splitlines()[0].startswith(expected_status)
        v_out.encode("cp1252")

        b_md_rc = main(["badge", *args, "--format", "md"])
        b_md_out = capsys.readouterr().out
        assert b_md_rc == 0
        assert expected_status in b_md_out
        b_md_out.encode("cp1252")

        b_json_rc = main(["badge", *args, "--format", "json"])
        b_json_out = capsys.readouterr().out
        assert b_json_rc == 0
        b_json_out.encode("cp1252")
        parsed = json.loads(b_json_out)
        assert parsed["status"] == expected_status
        assert parsed["verify_exit_code"] == expected_verify_rc
        assert isinstance(parsed["fail"], int)
        assert isinstance(parsed["warn"], int)


def _lines_outside_attest_section(text: str) -> list[tuple[int, str]]:
    """Return (lineno, line) pairs outside the `## ... Keyless CI Attestation ...` section."""
    result: list[tuple[int, str]] = []
    in_attest_section = False
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.startswith("## "):
            in_attest_section = "Keyless CI Attestation" in line
        if not in_attest_section:
            result.append((lineno, line))
    return result


def test_no_forbidden_signing_words_in_code_or_docs() -> None:
    """Enforce terminology boundary: signing words may appear ONLY in attest.py, attest doc sections, and test_attest.py."""
    forbidden = re.compile(r"\b(sign|signed|signing|signature)\b", re.IGNORECASE)
    allowed_code_files = {
        (REPO_ROOT / "foldguard" / "attest.py").resolve(),
    }
    code_targets = [
        *sorted((REPO_ROOT / "foldguard").rglob("*.py")),
        *sorted((REPO_ROOT / "foldguard").rglob("*.json")),
    ]
    hits: list[str] = []
    for path in code_targets:
        if path.resolve() in allowed_code_files:
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if forbidden.search(line):
                hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")

    for doc_name in ("README.md", "SPEC.md"):
        doc_path = REPO_ROOT / doc_name
        text = doc_path.read_text(encoding="utf-8")
        for lineno, line in _lines_outside_attest_section(text):
            if forbidden.search(line):
                hits.append(f"{doc_name}:{lineno}: {line.strip()}")

    assert hits == [], f"Forbidden signing words found outside attest scope: {hits}"
