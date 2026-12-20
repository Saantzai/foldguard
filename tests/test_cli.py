"""End-to-end CLI tests covering real public fixtures, synthetic fixtures, exit codes, formats, and cp1252 safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foldguard.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL = REPO_ROOT / "examples" / "real"
SYNTHETIC = REPO_ROOT / "examples" / "synthetic"


def test_cli_real_upstream_preflight_fixtures(capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Unedited official AF3 v4 JSON (KRAS G12C + Sotorasib) -> exit 0
    rc_af3 = main(["preflight", str(REAL / "af3_kras_g12c_sotorasib.json")])
    out_af3 = capsys.readouterr().out
    assert rc_af3 == 0
    assert "Status: PASS" in out_af3
    assert "Mode: af3" in out_af3

    # 2. Unedited official Boltz-2 affinity YAML -> WARN (0 errors, FG-PRE-BOLTZ-002 advisory)
    rc_boltz = main(["preflight", str(REAL / "boltz2_affinity.yaml")])
    out_boltz = capsys.readouterr().out
    assert rc_boltz == 0
    assert "Status: WARN" in out_boltz
    assert "0 error(s), 1 warning(s)" in out_boltz
    assert "FG-PRE-BOLTZ-002" in out_boltz

    rc_boltz_strict = main(["preflight", str(REAL / "boltz2_affinity.yaml"), "--strict"])
    _ = capsys.readouterr()
    assert rc_boltz_strict == 1

    # 3. Unedited official Boltz-2 FASTA -> auto-detects as boltz2 (not chai)
    rc_fa_skip = main(["preflight", str(REAL / "boltz2_prot.fasta"), "--no-path-check"])
    out_fa_skip = capsys.readouterr().out
    assert rc_fa_skip == 0
    assert "Status: PASS" in out_fa_skip
    assert "Mode: boltz2" in out_fa_skip

    # Without --no-path-check, flags missing relative MSA path ./examples/msa/seq2.a3m
    rc_fa_path = main(["preflight", str(REAL / "boltz2_prot.fasta"), "--format", "json"])
    out_fa_path = json.loads(capsys.readouterr().out)
    assert rc_fa_path == 1
    assert out_fa_path["findings"][0]["rule_id"] == "FG-PRE-BOLTZ-001"
    assert "seq2.a3m" in out_fa_path["findings"][0]["message"]


def test_cli_real_rcsb_structure_fixtures(capsys: pytest.CaptureFixture[str]) -> None:
    # 1. RCSB 2PTN PDB vs mmCIF (insertion codes 184A, 188A, 221A -> exact 223 residues, 0.0 A RMSD)
    rc_2ptn = main(["diff", str(REAL / "rcsb_2ptn.pdb"), str(REAL / "rcsb_2ptn.cif"), "--format", "json"])
    out_2ptn = json.loads(capsys.readouterr().out)
    assert rc_2ptn == 0
    assert out_2ptn["status"] == "PASS"
    metrics_2ptn = {m["name"]: m["delta"] for m in out_2ptn["metrics"]}
    assert metrics_2ptn["matched_residues"] == 223
    assert metrics_2ptn["only_in_a_residues"] == 0
    assert metrics_2ptn["only_in_b_residues"] == 0
    assert metrics_2ptn["aligned_ca_rmsd_angstrom"] == 0.0

    # 2. RCSB 1EJG crambin (55 raw CA lines across altlocs A/B/C -> 46 unique residues)
    rc_1ejg = main(["diff", str(REAL / "rcsb_1ejg.pdb"), str(REAL / "rcsb_1ejg.pdb"), "--format", "json"])
    out_1ejg = json.loads(capsys.readouterr().out)
    assert rc_1ejg == 0
    assert out_1ejg["status"] == "PASS"
    metrics_1ejg = {m["name"]: m["delta"] for m in out_1ejg["metrics"]}
    assert metrics_1ejg["matched_residues"] == 46

    # 3. RCSB 1B3A homodimer (chains A & B identical 67-aa sequence -> FG-DIFF-COORD-002 WARN)
    rc_1b3a = main(["diff", str(REAL / "rcsb_1b3a.pdb"), str(REAL / "rcsb_1b3a.pdb"), "--format", "json"])
    out_1b3a = json.loads(capsys.readouterr().out)
    assert rc_1b3a == 0
    assert out_1b3a["status"] == "WARN"
    metrics_1b3a = {m["name"]: m["delta"] for m in out_1b3a["metrics"]}
    assert metrics_1b3a["matched_residues"] == 134
    assert [f["rule_id"] for f in out_1b3a["findings"]] == ["FG-DIFF-COORD-002"]

    rc_1b3a_strict = main(["diff", str(REAL / "rcsb_1b3a.pdb"), str(REAL / "rcsb_1b3a.pdb"), "--strict"])
    _ = capsys.readouterr()
    assert rc_1b3a_strict == 1


def test_cli_preflight_synthetic_examples_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Valid AF3 JSON -> exit 0
    rc = main(["preflight", str(SYNTHETIC / "af3_valid.json")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Status: PASS" in out

    # 2. Broken AF3 JSON -> exit 1
    rc = main(["preflight", str(SYNTHETIC / "af3_broken.json")])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FG-PRE-AF3-001" in out
    assert "FG-PRE-AF3-002" in out
    assert "FG-PRE-AF3-003" in out

    # 3. Boltz-2 affinity trap -> WARN (exit 0 default, exit 1 with --strict)
    rc_warn = main(["preflight", str(SYNTHETIC / "boltz2_affinity_trap.yaml")])
    out_warn = capsys.readouterr().out
    assert rc_warn == 0
    assert "FG-PRE-BOLTZ-002" in out_warn

    rc_strict = main(["preflight", str(SYNTHETIC / "boltz2_affinity_trap.yaml"), "--strict"])
    _ = capsys.readouterr()
    assert rc_strict == 1

    # 4. LigandMPNN trap -> ERROR (exit 1)
    rc_mpnn = main(["preflight", str(SYNTHETIC / "ligandmpnn_trap.yaml")])
    out_mpnn = capsys.readouterr().out
    assert rc_mpnn == 1
    assert "FG-PRE-MPNN-001" in out_mpnn


def test_cli_diff_synthetic_examples_all_formats_and_cp1252_safety(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # PAE + metadata version drift -> exit 1; all 4 formats must encode cleanly in Windows cp1252
    for fmt in ("table", "json", "md", "html"):
        out_file = tmp_path / f"report.{fmt}"
        rc = main(
            [
                "diff",
                str(SYNTHETIC / "run_a_af3_301.json"),
                str(SYNTHETIC / "run_b_af3_304.json"),
                "--format",
                fmt,
                "--out",
                str(out_file),
            ]
        )
        _ = capsys.readouterr()
        assert rc == 1
        content = out_file.read_text(encoding="utf-8")
        content.encode("cp1252")  # Must never fail on Windows PowerShell/cmd.exe
        assert "FG-DIFF-PAE-001" in content
        assert "FG-DIFF-META-001" in content
        if fmt == "json":
            parsed = json.loads(content)
            assert parsed["status"] == "FAIL"
            assert parsed["summary"]["errors"] >= 2
        elif fmt == "html":
            assert "<!DOCTYPE html>" in content
        elif fmt == "md":
            assert "| Metric |" in content

    # PDB C-alpha RMSD drift -> exit 1 at default tol=0.5, exit 0 at generous tol=10.0
    rc_fail = main(["diff", str(SYNTHETIC / "run_a_ca.pdb"), str(SYNTHETIC / "run_b_ca.pdb")])
    out_fail = capsys.readouterr().out
    assert rc_fail == 1
    assert "FG-DIFF-COORD-001" in out_fail
    out_fail.encode("cp1252")

    rc_pass = main(
        [
            "diff",
            str(SYNTHETIC / "run_a_ca.pdb"),
            str(SYNTHETIC / "run_b_ca.pdb"),
            "--tol",
            "10.0",
        ]
    )
    _ = capsys.readouterr()
    assert rc_pass == 0


def test_cli_usage_and_io_errors_return_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing file -> exit 2
    rc = main(["preflight", str(tmp_path / "does_not_exist.json")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "not found" in err.lower()

    # Negative --tol -> exit 2
    rc_tol = main(
        [
            "diff",
            str(SYNTHETIC / "run_a_ca.pdb"),
            str(SYNTHETIC / "run_b_ca.pdb"),
            "--tol",
            "-1.0",
        ]
    )
    _ = capsys.readouterr()
    assert rc_tol == 2
