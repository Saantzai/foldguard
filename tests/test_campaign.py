"""Tests for Layer 3 pre-registered campaigns (`campaign init`, `seal --campaign`, `campaign verify`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foldguard.cli import main
from foldguard.seal import compute_receipt_hash, format_receipt_pretty, sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL = REPO_ROOT / "examples" / "real"
SYNTHETIC = REPO_ROOT / "examples" / "synthetic"
FIXED_TS = "2026-12-20T00:00:00Z"


def _write_plan(path: Path, planned_runs: list[dict], model: str = "af3") -> Path:
    plan = {
        "campaign_name": "kras_screening_batch_01",
        "model": model,
        "model_version": "3.0.4",
        "weights_sha256": "a" * 64,
        "planned_runs": planned_runs,
    }
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return path


def _make_second_af3_input(tmp_path: Path) -> Path:
    """Create a second valid AF3 input file (distinct seed and name, distinct SHA-256)."""
    base = json.loads((REAL / "af3_kras_g12c_sotorasib.json").read_text(encoding="utf-8"))
    base["name"] = "kras_g12c_sotorasib_run02"
    base["modelSeeds"] = [99]
    out = tmp_path / "af3_run02.json"
    out.write_bytes((json.dumps(base, indent=2) + "\n").encode("utf-8"))
    return out


def _write_run_meta(
    path: Path,
    model_version: str = "3.0.4",
    weights_sha256: str = "a" * 64,
    seed: int | str = 42,
) -> Path:
    path.write_text(
        json.dumps(
            {
                "model_version": model_version,
                "weights_sha256": weights_sha256,
                "seed": seed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _make_two_af3_campaign(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    af3_1 = REAL / "af3_kras_g12c_sotorasib.json"
    af3_2 = _make_second_af3_input(tmp_path)
    sha_1, _ = sha256_file(af3_1)
    sha_2, _ = sha256_file(af3_2)

    plan_path = _write_plan(
        tmp_path / "plan.json",
        [
            {"run_id": "run-01", "input_sha256": sha_1, "seed": 42},
            {"run_id": "run-02", "input_sha256": sha_2, "seed": "seed-99"},
        ],
        model="af3",
    )
    campaign_path = tmp_path / "campaign.json"
    rc = main(
        [
            "campaign",
            "init",
            "--plan",
            str(plan_path),
            "--out",
            str(campaign_path),
            "--created-at",
            FIXED_TS,
        ]
    )
    assert rc == 0
    return af3_1, af3_2, plan_path, campaign_path


def test_campaign_init_deterministic_and_rejects_invalid_plans(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    sha_a, _ = sha256_file(af3_in)
    plan_path = _write_plan(
        tmp_path / "plan.json",
        [
            {"run_id": "run-01", "input_sha256": sha_a, "seed": 1},
            {"run_id": "run-02", "input_sha256": sha_a, "seed": "s2"},
        ],
    )

    c1 = tmp_path / "c1.json"
    c2 = tmp_path / "c2.json"
    assert main(["campaign", "init", "--plan", str(plan_path), "--out", str(c1), "--created-at", FIXED_TS]) == 0
    out1 = capsys.readouterr().out
    out1.encode("cp1252")
    assert out1.splitlines()[0].startswith("CAMPAIGN INITIALIZED")

    assert main(["campaign", "init", "--plan", str(plan_path), "--out", str(c2), "--created-at", FIXED_TS]) == 0
    _ = capsys.readouterr()

    b1 = c1.read_bytes()
    b2 = c2.read_bytes()
    assert b1 == b2
    assert b1.endswith(b"\n") and not b1.endswith(b"\n\n")
    assert b"\r\n" not in b1

    parsed = json.loads(b1.decode("utf-8"))
    assert parsed["campaign_version"] == 1
    assert len(parsed["campaign_id"]) == 64
    assert parsed["created_at_utc"] == FIXED_TS

    # Duplicate run_id must be rejected with exit 2
    dup_plan = _write_plan(
        tmp_path / "dup_plan.json",
        [
            {"run_id": "dup", "input_sha256": sha_a, "seed": 1},
            {"run_id": "dup", "input_sha256": sha_a, "seed": 2},
        ],
    )
    dup_out = tmp_path / "dup_campaign.json"
    rc_dup = main(["campaign", "init", "--plan", str(dup_plan), "--out", str(dup_out)])
    err_dup = capsys.readouterr().err
    assert rc_dup == 2
    assert "duplicate run_id" in err_dup
    assert not dup_out.exists()

    # Invalid input_sha256 (not 64 hex) rejected with exit 2
    bad_plan = _write_plan(
        tmp_path / "bad_plan.json",
        [{"run_id": "r1", "input_sha256": "not-a-sha", "seed": 1}],
    )
    bad_out = tmp_path / "bad_campaign.json"
    rc_bad = main(["campaign", "init", "--plan", str(bad_plan), "--out", str(bad_out)])
    _ = capsys.readouterr()
    assert rc_bad == 2
    assert not bad_out.exists()

    # Boolean seed rejected with exit 2
    bool_plan = _write_plan(
        tmp_path / "bool_plan.json",
        [{"run_id": "r1", "input_sha256": sha_a, "seed": True}],
    )
    bool_out = tmp_path / "bool_campaign.json"
    rc_bool = main(["campaign", "init", "--plan", str(bool_plan), "--out", str(bool_out)])
    _ = capsys.readouterr()
    assert rc_bool == 2
    assert not bool_out.exists()


def test_seal_with_campaign_emits_v2_and_validates_membership_hash_and_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_1, af3_2, _, campaign_path = _make_two_af3_campaign(tmp_path)
    _ = capsys.readouterr()

    # Without --campaign: still emits v1 (no campaign key)
    r_v1 = tmp_path / "v1.json"
    assert main(["seal", "--input", str(af3_1), "--sealed-at", FIXED_TS, "--out", str(r_v1)]) == 0
    _ = capsys.readouterr()
    v1_data = json.loads(r_v1.read_text(encoding="utf-8"))
    assert v1_data["receipt_version"] == 1
    assert "campaign" not in v1_data

    # With --campaign + --run-id (and no --output, simulating a crashed run): emits v2
    r_v2 = tmp_path / "v2.json"
    rc = main(
        [
            "seal",
            "--input",
            str(af3_1),
            "--campaign",
            str(campaign_path),
            "--run-id",
            "run-01",
            "--sealed-at",
            FIXED_TS,
            "--out",
            str(r_v2),
        ]
    )
    seal_out = capsys.readouterr().out
    assert rc == 0
    seal_out.encode("cp1252")
    assert "campaign" in seal_out

    v2_data = json.loads(r_v2.read_text(encoding="utf-8"))
    camp_data = json.loads(campaign_path.read_text(encoding="utf-8"))
    assert v2_data["receipt_version"] == 2
    assert v2_data["artifacts"]["output"] is None
    assert v2_data["campaign"] == {
        "campaign_id": camp_data["campaign_id"],
        "run_id": "run-01",
    }

    # Existing verify command accepts receipt_version 2 (exit 0 with --input, exit 4 without)
    assert main(["verify", str(r_v2), "--input", str(af3_1)]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith("VERIFIED")
    assert main(["verify", str(r_v2)]) == 4
    assert capsys.readouterr().out.splitlines()[0].startswith("INTACT_UNCHECKED")

    # Unknown run_id -> exit 2, no receipt written
    bad_rid = tmp_path / "bad_rid.json"
    rc_rid = main(
        [
            "seal",
            "--input",
            str(af3_1),
            "--campaign",
            str(campaign_path),
            "--run-id",
            "does-not-exist",
            "--out",
            str(bad_rid),
        ]
    )
    _ = capsys.readouterr()
    assert rc_rid == 2
    assert not bad_rid.exists()

    # Input SHA-256 differs from planned run's input_sha256 -> exit 2, no receipt written
    bad_sha = tmp_path / "bad_sha.json"
    rc_sha = main(
        [
            "seal",
            "--input",
            str(af3_2),
            "--campaign",
            str(campaign_path),
            "--run-id",
            "run-01",
            "--out",
            str(bad_sha),
        ]
    )
    _ = capsys.readouterr()
    assert rc_sha == 2
    assert not bad_sha.exists()

    # Wrong model at seal time (even if input SHA-256 matches plan) -> exit 2, no receipt written
    boltz_in = REAL / "boltz2_affinity.yaml"
    boltz_sha, _ = sha256_file(boltz_in)
    mixed_plan = _write_plan(
        tmp_path / "mixed_plan.json",
        [{"run_id": "wrong-model-run", "input_sha256": boltz_sha, "seed": 1}],
        model="af3",
    )
    mixed_camp = tmp_path / "mixed_campaign.json"
    assert main(["campaign", "init", "--plan", str(mixed_plan), "--out", str(mixed_camp), "--created-at", FIXED_TS]) == 0
    _ = capsys.readouterr()

    wrong_model_out = tmp_path / "wrong_model_receipt.json"
    rc_wm = main(
        [
            "seal",
            "--input",
            str(boltz_in),
            "--campaign",
            str(mixed_camp),
            "--run-id",
            "wrong-model-run",
            "--out",
            str(wrong_model_out),
        ]
    )
    err_wm = capsys.readouterr().err
    assert rc_wm == 2
    assert "Model mismatch" in err_wm
    assert not wrong_model_out.exists()

    # Unpaired --campaign without --run-id -> exit 2
    unpaired = tmp_path / "unpaired.json"
    rc_unp = main(["seal", "--input", str(af3_1), "--campaign", str(campaign_path), "--out", str(unpaired)])
    _ = capsys.readouterr()
    assert rc_unp == 2
    assert not unpaired.exists()


def test_campaign_verify_complete_incomplete_mismatch_extra_and_precedence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_1, af3_2, _, campaign_path = _make_two_af3_campaign(tmp_path)
    _ = capsys.readouterr()

    receipts = tmp_path / "receipts"
    receipts.mkdir()

    meta_1 = _write_run_meta(tmp_path / "meta1.json", seed=42)
    meta_2 = _write_run_meta(tmp_path / "meta2.json", seed="seed-99")
    pred_out = tmp_path / "run01.pdb"
    pred_out.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n",
        encoding="utf-8",
    )
    r1 = receipts / "run-01.json"
    r2 = receipts / "run-02.json"
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_1),
                "--output",
                str(pred_out),
                "--run-meta",
                str(meta_1),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-01",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r1),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_2),
                "--run-meta",
                str(meta_2),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-02",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r2),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    # 1. COMPLETE (exit 0)
    rc0 = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out0 = capsys.readouterr().out
    assert rc0 == 0
    assert out0.splitlines()[0].startswith("COMPLETE")
    assert "unverified settings" not in out0
    assert "run-02" in out0  # informational note for crashed/no-output run
    out0.encode("cp1252")

    # 2. EXTRA (exit 3) via unplanned run_id receipt
    r_extra = receipts / "run-99.json"
    extra_data = json.loads(r1.read_text(encoding="utf-8"))
    extra_data["campaign"]["run_id"] = "run-99"
    extra_data["receipt_hash"] = compute_receipt_hash(extra_data)
    r_extra.write_bytes(format_receipt_pretty(extra_data).encode("utf-8"))

    rc3 = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out3 = capsys.readouterr().out
    assert rc3 == 3
    assert out3.splitlines()[0].startswith("EXTRA")
    assert "run-99" in out3
    out3.encode("cp1252")
    r_extra.unlink()

    # 3. EXTRA (exit 3) via duplicate receipt sharing run-01
    r_dup = receipts / "run-01-dup.json"
    r_dup.write_bytes(r1.read_bytes())
    rc3_dup = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out3_dup = capsys.readouterr().out
    assert rc3_dup == 3
    assert out3_dup.splitlines()[0].startswith("EXTRA")
    assert "run-01" in out3_dup
    r_dup.unlink()

    # 4. MISMATCH (exit 1) via tampered receipt_hash
    r2_orig_bytes = r2.read_bytes()
    tampered = json.loads(r2_orig_bytes.decode("utf-8"))
    tampered["run_metadata"]["model_version"] = "tampered"
    r2.write_bytes(format_receipt_pretty(tampered).encode("utf-8"))

    rc1_hash = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out1_hash = capsys.readouterr().out
    assert rc1_hash == 1
    assert out1_hash.splitlines()[0].startswith("MISMATCH")
    assert "run-02" in out1_hash

    # Precedence: MISMATCH (1) > EXTRA (3)
    r_extra.write_bytes(format_receipt_pretty(extra_data).encode("utf-8"))
    rc_prec_1_3 = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out_prec_1_3 = capsys.readouterr().out
    assert rc_prec_1_3 == 1
    assert "run-02" in out_prec_1_3
    assert "run-99" in out_prec_1_3
    r_extra.unlink()

    # 5. MISMATCH (exit 1) via wrong campaign_id (even with recomputed receipt_hash)
    wrong_cid = json.loads(r2_orig_bytes.decode("utf-8"))
    wrong_cid["campaign"]["campaign_id"] = "f" * 64
    wrong_cid["receipt_hash"] = compute_receipt_hash(wrong_cid)
    r2.write_bytes(format_receipt_pretty(wrong_cid).encode("utf-8"))
    rc1_cid = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out1_cid = capsys.readouterr().out
    assert rc1_cid == 1
    assert "campaign_id mismatch" in out1_cid

    # 6. MISMATCH (exit 1) via input_sha256 differing from plan (even with recomputed receipt_hash)
    wrong_in = json.loads(r2_orig_bytes.decode("utf-8"))
    wrong_in["artifacts"]["input"]["sha256"] = "0" * 64
    wrong_in["receipt_hash"] = compute_receipt_hash(wrong_in)
    r2.write_bytes(format_receipt_pretty(wrong_in).encode("utf-8"))
    rc1_in = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out1_in = capsys.readouterr().out
    assert rc1_in == 1
    assert "input_sha256 mismatch" in out1_in

    # 7. INCOMPLETE (exit 2) via dropped run-02 (cherry-picking signal)
    r2.unlink()
    rc2 = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out2 = capsys.readouterr().out
    assert rc2 == 2
    assert out2.splitlines()[0].startswith("INCOMPLETE")
    assert "run-02" in out2
    out2.encode("cp1252")

    # Precedence: INCOMPLETE (2) > MISMATCH (1) > EXTRA (3)
    r1_bad = json.loads(r1.read_text(encoding="utf-8"))
    r1_bad["run_metadata"]["model_version"] = "edited"
    r1.write_bytes(format_receipt_pretty(r1_bad).encode("utf-8"))
    r_extra.write_bytes(format_receipt_pretty(extra_data).encode("utf-8"))

    rc_prec_2_1_3 = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out_prec_2_1_3 = capsys.readouterr().out
    assert rc_prec_2_1_3 == 2
    assert "run-02" in out_prec_2_1_3
    assert "run-01" in out_prec_2_1_3
    assert "run-99" in out_prec_2_1_3


def test_campaign_verify_enforces_plan_settings_and_require_meta(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_1 = REAL / "af3_kras_g12c_sotorasib.json"
    sha_1, _ = sha256_file(af3_1)
    plan_path = _write_plan(
        tmp_path / "plan.json",
        [{"run_id": "run-01", "input_sha256": sha_1, "seed": 42}],
        model="af3",
    )
    campaign_path = tmp_path / "campaign.json"
    assert main(["campaign", "init", "--plan", str(plan_path), "--out", str(campaign_path), "--created-at", FIXED_TS]) == 0
    _ = capsys.readouterr()

    receipts = tmp_path / "receipts"
    receipts.mkdir()
    r1 = receipts / "run-01.json"

    # Case A: Sealed without --run-meta (NOT_DECLARED) -> exit 0, listed under "unverified settings"
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_1),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-01",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r1),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    rc_unv = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out_unv = capsys.readouterr().out
    assert rc_unv == 0
    assert out_unv.splitlines()[0].startswith("COMPLETE")
    assert "unverified settings" in out_unv
    assert "run-01" in out_unv
    out_unv.encode("cp1252")

    # Case B: Same NOT_DECLARED receipt with --require-meta -> exit 2 INCOMPLETE
    rc_req = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts), "--require-meta"])
    out_req = capsys.readouterr().out
    assert rc_req == 2
    assert out_req.splitlines()[0].startswith("INCOMPLETE")
    assert "unverified settings" in out_req
    assert "NOT_DECLARED" in out_req

    # Case C: Sealed with matching --run-meta -> --require-meta passes with exit 0
    good_meta = _write_run_meta(tmp_path / "good_meta.json", model_version="3.0.4", weights_sha256="a" * 64, seed=42)
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_1),
                "--run-meta",
                str(good_meta),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-01",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r1),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    base_bytes = r1.read_bytes()

    rc_good = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts), "--require-meta"])
    out_good = capsys.readouterr().out
    assert rc_good == 0
    assert "unverified settings" not in out_good

    # Case D: Wrong model in receipt (rehashed) -> exit 1 MISMATCH
    d_model = json.loads(base_bytes.decode("utf-8"))
    d_model["model"] = "boltz2"
    d_model["receipt_hash"] = compute_receipt_hash(d_model)
    r1.write_bytes(format_receipt_pretty(d_model).encode("utf-8"))
    rc_m = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out_m = capsys.readouterr().out
    assert rc_m == 1
    assert out_m.splitlines()[0].startswith("MISMATCH")
    assert "model mismatch" in out_m

    # Case E: Wrong declared seed -> exit 1 MISMATCH
    bad_seed_meta = _write_run_meta(tmp_path / "bad_seed.json", seed=999)
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_1),
                "--run-meta",
                str(bad_seed_meta),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-01",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r1),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    rc_s = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out_s = capsys.readouterr().out
    assert rc_s == 1
    assert "seed mismatch" in out_s

    # Case F: Wrong declared model_version -> exit 1 MISMATCH
    bad_mv_meta = _write_run_meta(tmp_path / "bad_mv.json", model_version="3.0.1")
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_1),
                "--run-meta",
                str(bad_mv_meta),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-01",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r1),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    rc_mv = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out_mv = capsys.readouterr().out
    assert rc_mv == 1
    assert "model_version mismatch" in out_mv

    # Case G: Wrong declared weights_sha256 -> exit 1 MISMATCH
    bad_w_meta = _write_run_meta(tmp_path / "bad_w.json", weights_sha256="b" * 64)
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_1),
                "--run-meta",
                str(bad_w_meta),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-01",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r1),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    rc_w = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out_w = capsys.readouterr().out
    assert rc_w == 1
    assert "weights_sha256 mismatch" in out_w


def test_campaign_verify_require_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_1 = REAL / "af3_kras_g12c_sotorasib.json"
    sha_1, _ = sha256_file(af3_1)
    plan_path = _write_plan(
        tmp_path / "plan.json",
        [{"run_id": "run-01", "input_sha256": sha_1, "seed": 42}],
        model="af3",
    )
    campaign_path = tmp_path / "campaign.json"
    assert main(["campaign", "init", "--plan", str(plan_path), "--out", str(campaign_path), "--created-at", FIXED_TS]) == 0
    _ = capsys.readouterr()

    receipts = tmp_path / "receipts"
    receipts.mkdir()
    r1 = receipts / "run-01.json"

    # Sealed without --output: default returns 0 COMPLETE, --require-outputs returns 2 INCOMPLETE
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_1),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-01",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r1),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)]) == 0
    _ = capsys.readouterr()

    rc_req_out = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts), "--require-outputs"])
    out_req_out = capsys.readouterr().out
    assert rc_req_out == 2
    assert out_req_out.splitlines()[0].startswith("INCOMPLETE")
    assert "missing outputs" in out_req_out
    assert "run-01" in out_req_out

    # Sealed with --output: --require-outputs returns 0 COMPLETE
    pred_out = tmp_path / "pred.pdb"
    pred_out.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n",
        encoding="utf-8",
    )
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_1),
                "--output",
                str(pred_out),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-01",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r1),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    rc_ok = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts), "--require-outputs"])
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert out_ok.splitlines()[0].startswith("COMPLETE")


def test_campaign_verify_other_json_files_in_receipts_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    af3_1 = REAL / "af3_kras_g12c_sotorasib.json"
    sha_1, _ = sha256_file(af3_1)
    plan_path = _write_plan(
        tmp_path / "plan.json",
        [{"run_id": "run-01", "input_sha256": sha_1, "seed": 42}],
        model="af3",
    )

    # Put campaign.json directly inside the receipts directory!
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    campaign_path = receipts / "campaign.json"
    assert main(["campaign", "init", "--plan", str(plan_path), "--out", str(campaign_path), "--created-at", FIXED_TS]) == 0

    r1 = receipts / "run-01.json"
    assert (
        main(
            [
                "seal",
                "--input",
                str(af3_1),
                "--campaign",
                str(campaign_path),
                "--run-id",
                "run-01",
                "--sealed-at",
                FIXED_TS,
                "--out",
                str(r1),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    # Add an unrelated JSON file
    notes = receipts / "notes.json"
    notes.write_text('{"note": "lab scratch metadata"}\n', encoding="utf-8")

    # campaign.json itself + unrelated JSON must be listed under "other files", never silently skipped
    rc_other = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out_other = capsys.readouterr().out
    assert rc_other == 0
    assert out_other.splitlines()[0].startswith("COMPLETE")
    assert "other files" in out_other
    assert "campaign.json" in out_other
    assert "notes.json" in out_other
    out_other.encode("cp1252")

    # Adding a v1 receipt (no campaign) inside --receipts must count as EXTRA (3) and be listed
    v1_receipt = receipts / "stray_v1.json"
    assert main(["seal", "--input", str(af3_1), "--sealed-at", FIXED_TS, "--out", str(v1_receipt)]) == 0
    _ = capsys.readouterr()

    rc_v1 = main(["campaign", "verify", str(campaign_path), "--receipts", str(receipts)])
    out_v1 = capsys.readouterr().out
    assert rc_v1 == 3
    assert out_v1.splitlines()[0].startswith("EXTRA")
    assert "stray_v1.json" in out_v1
    assert "campaign.json" in out_v1
    assert "notes.json" in out_v1
    out_v1.encode("cp1252")


def test_campaign_verify_malformed_campaign_and_preflight_fail_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Malformed campaign.json -> exit 2 INCOMPLETE
    bad_camp = tmp_path / "malformed.json"
    bad_camp.write_text('{"campaign_version": 1}\n', encoding="utf-8")
    rdir = tmp_path / "empty"
    rdir.mkdir()
    rc_mal = main(["campaign", "verify", str(bad_camp), "--receipts", str(rdir)])
    out_mal = capsys.readouterr().out
    assert rc_mal == 2
    assert out_mal.splitlines()[0].startswith("INCOMPLETE")

    # Campaign containing a preflight-FAIL AF3 run (sealed with exit 1) still verifies COMPLETE (0)
    broken = SYNTHETIC / "af3_broken.json"
    sha_broken, _ = sha256_file(broken)
    plan_p = _write_plan(
        tmp_path / "fail_plan.json",
        [{"run_id": "broken-01", "input_sha256": sha_broken, "seed": 7}],
        model="af3",
    )
    camp_p = tmp_path / "fail_campaign.json"
    assert main(["campaign", "init", "--plan", str(plan_p), "--out", str(camp_p), "--created-at", FIXED_TS]) == 0
    rec_dir = tmp_path / "fail_receipts"
    rec_dir.mkdir()
    rc_seal = main(
        [
            "seal",
            "--input",
            str(broken),
            "--campaign",
            str(camp_p),
            "--run-id",
            "broken-01",
            "--sealed-at",
            FIXED_TS,
            "--out",
            str(rec_dir / "broken-01.json"),
        ]
    )
    _ = capsys.readouterr()
    assert rc_seal == 1  # receipt written honestly with preflight FAIL

    rc_ver = main(["campaign", "verify", str(camp_p), "--receipts", str(rec_dir)])
    out_ver = capsys.readouterr().out
    assert rc_ver == 0
    assert out_ver.splitlines()[0].startswith("COMPLETE")
    assert "broken-01" in out_ver
