"""Unit tests for all 13 FG-PRE-* preflight rules and deterministic model detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from foldguard.models import FoldGuardUsageError, Severity
from foldguard.preflight import run_preflight


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _write_yaml(path: Path, payload: object) -> Path:
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_af3_valid_passes(tmp_path: Path) -> None:
    msa = tmp_path / "chain_a.a3m"
    msa.write_text(">q\nACDEFGHIK\n", encoding="utf-8")
    tpl = tmp_path / "tpl.cif"
    tpl.write_text("data_tpl\n", encoding="utf-8")
    p = _write_json(
        tmp_path / "af3_ok.json",
        {
            "name": "valid_complex",
            "dialect": "alphafold3",
            "version": 2,
            "modelSeeds": [1, 2],
            "userCCD": "data_LIG\n_chem_comp.id LIG\n",
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": "ACDEFGHIK",
                        "unpairedMsaPath": str(msa),
                        "templates": [
                            {
                                "mmcifPath": str(tpl),
                                "queryIndices": [0, 1, 2],
                                "templateIndices": [0, 1, 2],
                            }
                        ],
                    }
                },
                {"ligand": {"id": "B", "ccdCodes": ["LIG"]}},
            ],
        },
    )
    rep = run_preflight(p)
    assert rep.detected_mode == "af3"
    assert rep.status == "PASS"
    assert rep.findings == []


def test_af3_001_002_003_triggers_and_no_path_check(tmp_path: Path) -> None:
    p = _write_json(
        tmp_path / "af3_bad.json",
        {
            "name": "",
            "dialect": "wrong_dialect",
            "version": 0,
            "modelSeeds": [1, 1],
            "userCCDPath": "nonexistent.cif",
            "sequences": [
                {
                    "protein": {
                        "id": "a_bad",
                        "sequence": "ACDEFZ",
                        "unpairedMsa": ">q\nACDEF\n",
                        "unpairedMsaPath": "missing.a3m",
                        "templates": [
                            {
                                "mmcifPath": "missing_tpl.cif",
                                "queryIndices": [0, 99],
                                "templateIndices": [0],
                            }
                        ],
                    }
                },
                {"ligand": {"id": "a_bad", "smiles": "CCO", "ccdCodes": ["EOH"]}},
            ],
        },
    )
    rep = run_preflight(p, model="af3")
    rule_ids = {f.rule_id for f in rep.findings}
    assert {"FG-PRE-AF3-001", "FG-PRE-AF3-002", "FG-PRE-AF3-003"}.issubset(rule_ids)
    assert rep.status == "FAIL"

    # --no-path-check suppresses missing local file checks while retaining schema/logic errors
    rep_no_path = run_preflight(p, model="af3", no_path_check=True)
    msgs = " ".join(f.message for f in rep_no_path.findings)
    assert "does not exist" not in msgs
    assert "FG-PRE-AF3-003" in {f.rule_id for f in rep_no_path.findings}


def test_af3_004_xla_cache_and_provenance(tmp_path: Path) -> None:
    bad = _write_yaml(
        tmp_path / "af3_manifest_bad.yaml",
        {"tool": "af3", "runtime": {"af3_version": "3.0.4"}, "env": {}},
    )
    rep_bad = run_preflight(bad)
    assert rep_bad.detected_mode == "af3"
    assert rep_bad.status == "WARN"
    assert all(f.rule_id == "FG-PRE-AF3-004" for f in rep_bad.findings)
    assert len(rep_bad.findings) == 2

    good = _write_yaml(
        tmp_path / "af3_manifest_good.yaml",
        {
            "tool": "af3",
            "env": {"JAX_COMPILATION_CACHE_DIR": "/cache/jax"},
            "runtime": {
                "af3_version": "3.0.4",
                "jax_version": "0.4.35",
                "gpu_arch": "A100",
                "weights_sha256": "abc123",
            },
        },
    )
    rep_good = run_preflight(good)
    assert rep_good.status == "PASS"


def test_boltz2_001_and_002(tmp_path: Path) -> None:
    bad_ref = _write_yaml(
        tmp_path / "boltz_bad.yaml",
        {
            "sequences": [
                {"protein": {"id": "A", "sequence": "ACDEFGHIK"}},
                {"ligand": {"id": "B", "smiles": "CCO"}},
            ],
            "properties": [{"affinity": {"binder": "Z"}}],
        },
    )
    rep = run_preflight(bad_ref)
    assert rep.detected_mode == "boltz2"
    rule_ids = {f.rule_id for f in rep.findings}
    assert "FG-PRE-BOLTZ-001" in rule_ids
    assert "FG-PRE-BOLTZ-002" in rule_ids
    assert rep.status == "FAIL"

    # Structure-only Boltz-2 YAML with msa: empty passes cleanly
    good_struct = _write_yaml(
        tmp_path / "boltz_good_struct.yaml",
        {
            "sequences": [
                {"protein": {"id": "A", "sequence": "ACDEFGHIK", "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": "CCO"}},
            ],
        },
    )
    assert run_preflight(good_struct).status == "PASS"

    # Valid Boltz-2 affinity YAML emits only the contested-reproducibility advisory WARN
    good_aff = _write_yaml(
        tmp_path / "boltz_good_affinity.yaml",
        {
            "sequences": [
                {"protein": {"id": "A", "sequence": "ACDEFGHIK", "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": "CCO"}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
        },
    )
    rep_aff = run_preflight(good_aff)
    assert rep_aff.status == "WARN"
    assert [f.rule_id for f in rep_aff.findings] == ["FG-PRE-BOLTZ-002"]
    assert "contested" in rep_aff.findings[0].message.lower()


def test_boltz2_002_warns_even_with_affinity_mw_correction_true(tmp_path: Path) -> None:
    # Regression guard: FG-PRE-BOLTZ-002 must not suppress the warning when affinity_mw_correction is enabled
    yaml_with_flag = _write_yaml(
        tmp_path / "boltz_aff_with_flag.yaml",
        {
            "sequences": [
                {"protein": {"id": "A", "sequence": "ACDEFGHIK", "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": "CCO"}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
            "affinity_mw_correction": True,
        },
    )
    rep = run_preflight(yaml_with_flag)
    assert rep.detected_mode == "boltz2"
    assert rep.status == "WARN"
    assert rep.summary["errors"] == 0
    assert [f.rule_id for f in rep.findings] == ["FG-PRE-BOLTZ-002"]


def test_af3_user_ccd_and_user_ccd_path_mutually_exclusive(tmp_path: Path) -> None:
    ccd = tmp_path / "custom.cif"
    ccd.write_text("data_MYL\n_chem_comp.id MYL\n", encoding="utf-8")
    p = _write_json(
        tmp_path / "af3_both_ccd.json",
        {
            "name": "both_ccd",
            "dialect": "alphafold3",
            "version": 4,
            "modelSeeds": [1],
            "userCCD": "data_MYL\n_chem_comp.id MYL\n",
            "userCCDPath": str(ccd),
            "sequences": [{"protein": {"id": "A", "sequence": "ACDEFGHIK"}}],
        },
    )
    rep = run_preflight(p)
    assert rep.status == "FAIL"
    assert any(
        f.rule_id == "FG-PRE-AF3-002" and "mutually exclusive" in f.message.lower()
        for f in rep.findings
    )


def test_boltz2_fasta_autodetect_and_msa_path_check(tmp_path: Path) -> None:
    fa = tmp_path / "boltz_example.fasta"
    fa.write_text(
        ">A|protein|./missing_seq.a3m\nACDEFGHIK\n"
        ">B|protein|empty\nLMNPQRSTV\n"
        ">C|ccd\nSAH\n"
        ">D|smiles\nCCO\n",
        encoding="utf-8",
    )
    rep_fail = run_preflight(fa)
    assert rep_fail.detected_mode == "boltz2"
    assert rep_fail.status == "FAIL"
    assert [f.rule_id for f in rep_fail.findings] == ["FG-PRE-BOLTZ-001"]
    assert "missing_seq.a3m" in rep_fail.findings[0].message

    rep_skip = run_preflight(fa, no_path_check=True)
    assert rep_skip.detected_mode == "boltz2"
    assert rep_skip.status == "PASS"
    assert rep_skip.findings == []


def test_chai_001_fasta_and_002_seed_caveat(tmp_path: Path) -> None:
    bad_fa = tmp_path / "chai_bad.fasta"
    bad_fa.write_text(">unknown|name=x\nACDEF\n>protein|name=p1\nACDEFZ\n", encoding="utf-8")
    rep_bad = run_preflight(bad_fa)
    assert rep_bad.detected_mode == "chai"
    assert rep_bad.status == "FAIL"
    assert all(f.rule_id == "FG-PRE-CHAI-001" for f in rep_bad.findings)

    good_fa = tmp_path / "chai_good.fasta"
    good_fa.write_text(">protein|name=p1\nACDEFGHIK\n>ligand|name=l1\nCCO\n", encoding="utf-8")
    assert run_preflight(good_fa).status == "PASS"

    seed_manifest = _write_yaml(
        tmp_path / "chai_run.yaml",
        {"tool": "chai", "seed": 42, "cli_args": ["chai-lab", "fold", "--seed", "42"]},
    )
    rep_seed = run_preflight(seed_manifest)
    assert rep_seed.status == "WARN"
    assert [f.rule_id for f in rep_seed.findings] == ["FG-PRE-CHAI-002"]


def test_openfold3_001_and_002(tmp_path: Path) -> None:
    bad = _write_json(
        tmp_path / "of3_bad.json",
        {
            "model_version": "openfold3-preview2",
            "backend": "amd_rocm_rocblaslt",
            "selection_strategy": "confidence_only",
            "queries": {
                "q1": {
                    "chains": [
                        {"molecule_type": "rna", "chain_ids": ["A"], "sequence": "AUGC"},
                        {"molecule_type": "ligand", "chain_ids": ["B"]},
                    ]
                }
            },
        },
    )
    rep = run_preflight(bad)
    assert rep.detected_mode == "openfold3"
    rids = [f.rule_id for f in rep.findings]
    assert "FG-PRE-OF3-001" in rids
    assert rids.count("FG-PRE-OF3-002") == 2

    # Single-sample manifest without confidence_only or ROCm RNA must NOT warn
    good = _write_json(
        tmp_path / "of3_good.json",
        {
            "model_version": "openfold3-preview2",
            "backend": "cuda",
            "num_diffusion_samples": 1,
            "queries": {
                "q1": {
                    "chains": [
                        {"molecule_type": "protein", "chain_ids": ["A"], "sequence": "ACDEFGHIK"},
                        {"molecule_type": "ligand", "chain_ids": ["B"], "smiles": "CCO"},
                    ]
                }
            },
        },
    )
    assert run_preflight(good).status == "PASS"


def test_bindcraft_001_seed_caveat(tmp_path: Path) -> None:
    cfg = _write_json(
        tmp_path / "bindcraft.json",
        {"starting_seq": "ACDEF", "lengths": [65, 100], "seed": 7},
    )
    rep = run_preflight(cfg)
    assert rep.detected_mode == "bindcraft"
    assert rep.status == "WARN"
    assert [f.rule_id for f in rep.findings] == ["FG-PRE-BINDCRAFT-001"]

    cfg_no_seed = _write_json(tmp_path / "bindcraft_ok.json", {"starting_seq": "ACDEF"})
    assert run_preflight(cfg_no_seed).status == "PASS"


def test_ligandmpnn_001_bias_trap(tmp_path: Path) -> None:
    trap = _write_yaml(
        tmp_path / "mpnn_trap.yaml",
        {"model_type": "proteinmpnn", "bias_by_res_jsonl": "bias.jsonl"},
    )
    rep = run_preflight(trap)
    assert rep.detected_mode == "ligandmpnn"
    assert rep.status == "FAIL"
    assert rep.findings[0].rule_id == "FG-PRE-MPNN-001"
    assert rep.findings[0].severity == Severity.ERROR

    safe = _write_yaml(
        tmp_path / "mpnn_safe.yaml",
        {"model_type": "ligand_mpnn", "bias_by_res_jsonl": "bias.jsonl"},
    )
    assert run_preflight(safe).status == "PASS"


def test_evo2_001_pruned_layers(tmp_path: Path) -> None:
    bad = _write_json(
        tmp_path / "evo2_bad.json",
        {"model_name": "evo2_20b", "expected_num_layers": 50, "actual_num_layers": 24},
    )
    rep = run_preflight(bad)
    assert rep.detected_mode == "evo2"
    assert rep.status == "FAIL"
    assert [f.rule_id for f in rep.findings] == ["FG-PRE-EVO2-001"]

    good = _write_json(
        tmp_path / "evo2_good.json",
        {"model_name": "evo2_20b", "expected_num_layers": 50, "actual_num_layers": 50, "sanity_passed": True},
    )
    assert run_preflight(good).status == "PASS"


def test_ambiguous_model_raises_usage_error(tmp_path: Path) -> None:
    p = _write_json(tmp_path / "mystery.json", {"foo": "bar"})
    with pytest.raises(FoldGuardUsageError):
        run_preflight(p)
