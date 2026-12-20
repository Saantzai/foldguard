"""Unit tests for all 8 FG-DIFF-* rules, pure-Python Kabsch RMSD, and PDB/mmCIF parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

from foldguard.diff import run_diff
from foldguard.math_utils import kabsch_rmsd
from foldguard.parsers import parse_mmcif_ca, parse_pdb_ca


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _rotate_and_translate(
    pts: list[tuple[float, float, float]],
    angle_z: float,
    angle_x: float,
    shift: tuple[float, float, float],
) -> list[tuple[float, float, float]]:
    cz, sz = math.cos(angle_z), math.sin(angle_z)
    cx, sx = math.cos(angle_x), math.sin(angle_x)
    out: list[tuple[float, float, float]] = []
    for x, y, z in pts:
        # Rotate around Z then X
        x1 = x * cz - y * sz
        y1 = x * sz + y * cz
        z1 = z
        x2 = x1
        y2 = y1 * cx - z1 * sx
        z2 = y1 * sx + z1 * cx
        out.append((x2 + shift[0], y2 + shift[1], z2 + shift[2]))
    return out


def test_kabsch_rigid_transform_invariance_and_analytical_perturbation() -> None:
    pts = [
        (0.0, 0.0, 0.0),
        (3.8, 0.0, 0.0),
        (6.4, 2.7, 0.5),
        (9.8, 4.1, 1.2),
        (12.9, 2.2, 2.9),
        (16.1, 3.8, 4.1),
    ]
    transformed = _rotate_and_translate(pts, angle_z=1.1, angle_x=0.7, shift=(15.0, -23.5, 42.1))
    assert kabsch_rmsd(pts, transformed) < 1e-9

    # Analytical perturbation: shift each point along +/-X with zero centroid & zero torque
    sym = [(-2.0, -1.0, 0.0), (2.0, -1.0, 0.0), (-2.0, 1.0, 0.0), (2.0, 1.0, 0.0)]
    pert = [(-2.0, -1.0, 0.5), (2.0, -1.0, -0.5), (-2.0, 1.0, -0.5), (2.0, 1.0, 0.5)]
    assert abs(kabsch_rmsd(sym, pert) - 0.5) < 1e-6


def _pdb_ca_line(
    serial: int,
    resname: str,
    chain: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    altloc: str = " ",
    icode: str = " ",
    occ: float = 1.0,
) -> str:
    return (
        f"ATOM  {serial:5d}  CA {altloc:1s}{resname:>3s} {chain:1s}{resseq:4d}{icode:1s}   "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f} 90.00           C\n"
    )


def test_pdb_and_mmcif_parser_equivalence_and_coord_diff(tmp_path: Path) -> None:
    pdb_a = tmp_path / "a.pdb"
    pdb_a.write_text(
        _pdb_ca_line(1, "ALA", "A", 1, 1.0, 2.0, 3.0)
        + _pdb_ca_line(2, "GLY", "A", 2, 4.8, 2.0, 3.0)
        + _pdb_ca_line(3, "VAL", "A", 3, 7.2, 4.5, 3.5)
        + _pdb_ca_line(4, "LEU", "A", 4, 10.1, 5.8, 4.9),
        encoding="utf-8",
    )
    cif_b = tmp_path / "b.cif"
    cif_b.write_text(
        "data_test\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "ATOM CA . ALA A 1 ? 1.000 2.000 3.000 1.00\n"
        "ATOM CA . GLY A 2 ? 4.800 2.000 3.000 1.00\n"
        "ATOM CA . VAL A 3 ? 7.200 4.500 3.500 1.00\n"
        "ATOM CA . LEU A 4 ? 10.100 5.800 4.900 1.00\n",
        encoding="utf-8",
    )
    assert parse_pdb_ca(pdb_a) == parse_mmcif_ca(cif_b)
    rep_pass = run_diff(pdb_a, cif_b)
    assert rep_pass.status == "PASS"
    assert rep_pass.detected_mode == "coord"

    pdb_drifted = tmp_path / "drifted.pdb"
    pdb_drifted.write_text(
        _pdb_ca_line(1, "ALA", "A", 1, 1.0, 2.0, 3.0)
        + _pdb_ca_line(2, "GLY", "A", 2, 4.8, 2.0, 3.0)
        + _pdb_ca_line(3, "VAL", "A", 3, 7.2, 8.5, 7.5)
        + _pdb_ca_line(4, "LEU", "A", 4, 14.1, 1.8, 9.9),
        encoding="utf-8",
    )
    rep_fail = run_diff(pdb_a, pdb_drifted, tol=0.5)
    assert rep_fail.status == "FAIL"
    assert [f.rule_id for f in rep_fail.findings] == ["FG-DIFF-COORD-001"]


def test_altloc_deterministic_selection_pdb_and_mmcif(tmp_path: Path) -> None:
    # Residue 1: blank (occ 0.5) vs A (occ 0.9) -> picks blank
    # Residue 2: B (occ 0.8) vs A (occ 0.2) -> picks A
    # Residue 3: B (occ 0.35) vs C (occ 0.65) -> picks C (highest occupancy fallback)
    # Residue 4: D (occ 0.50) vs B (occ 0.50) -> picks B (alphabetical tie-breaker)
    pdb = tmp_path / "altlocs.pdb"
    pdb.write_text(
        _pdb_ca_line(1, "ALA", "A", 1, 1.0, 0.0, 0.0, altloc="A", occ=0.90)
        + _pdb_ca_line(2, "ALA", "A", 1, 1.5, 0.0, 0.0, altloc=" ", occ=0.50)
        + _pdb_ca_line(3, "GLY", "A", 2, 4.0, 1.0, 0.0, altloc="B", occ=0.80)
        + _pdb_ca_line(4, "GLY", "A", 2, 4.5, 1.0, 0.0, altloc="A", occ=0.20)
        + _pdb_ca_line(5, "VAL", "A", 3, 7.0, 2.0, 0.0, altloc="B", occ=0.35)
        + _pdb_ca_line(6, "VAL", "A", 3, 7.5, 2.0, 0.0, altloc="C", occ=0.65)
        + _pdb_ca_line(7, "LEU", "A", 4, 10.0, 3.0, 0.0, altloc="D", occ=0.50)
        + _pdb_ca_line(8, "LEU", "A", 4, 10.5, 3.0, 0.0, altloc="B", occ=0.50),
        encoding="utf-8",
    )
    cif = tmp_path / "altlocs.cif"
    cif.write_text(
        "data_alt\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "ATOM CA A ALA A 1 ? 1.000 0.000 0.000 0.90\n"
        "ATOM CA . ALA A 1 ? 1.500 0.000 0.000 0.50\n"
        "ATOM CA B GLY A 2 ? 4.000 1.000 0.000 0.80\n"
        "ATOM CA A GLY A 2 ? 4.500 1.000 0.000 0.20\n"
        "ATOM CA B VAL A 3 ? 7.000 2.000 0.000 0.35\n"
        "ATOM CA C VAL A 3 ? 7.500 2.000 0.000 0.65\n"
        "ATOM CA D LEU A 4 ? 10.000 3.000 0.000 0.50\n"
        "ATOM CA B LEU A 4 ? 10.500 3.000 0.000 0.50\n",
        encoding="utf-8",
    )
    atoms_pdb = parse_pdb_ca(pdb)
    atoms_cif = parse_mmcif_ca(cif)
    assert len(atoms_pdb) == 4
    assert atoms_pdb == atoms_cif
    assert [a.altloc for a in atoms_pdb] == ["", "A", "C", "B"]
    assert [a.x for a in atoms_pdb] == [1.5, 4.5, 7.5, 10.5]


def test_insertion_codes_keyed_distinctly_pdb_and_mmcif(tmp_path: Path) -> None:
    pdb = tmp_path / "icodes.pdb"
    pdb.write_text(
        _pdb_ca_line(1, "TYR", "A", 52, 0.0, 0.0, 0.0, icode=" ")
        + _pdb_ca_line(2, "SER", "A", 52, 3.8, 0.0, 0.0, icode="A")
        + _pdb_ca_line(3, "GLY", "A", 52, 6.5, 2.5, 0.0, icode="B")
        + _pdb_ca_line(4, "ALA", "A", 53, 9.9, 3.1, 1.4, icode=" "),
        encoding="utf-8",
    )
    cif = tmp_path / "icodes.cif"
    cif.write_text(
        "data_ic\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "ATOM CA . TYR A 52 ? 0.000 0.000 0.000 1.00\n"
        "ATOM CA . SER A 52 A 3.800 0.000 0.000 1.00\n"
        "ATOM CA . GLY A 52 B 6.500 2.500 0.000 1.00\n"
        "ATOM CA . ALA A 53 ? 9.900 3.100 1.400 1.00\n",
        encoding="utf-8",
    )
    atoms_pdb = parse_pdb_ca(pdb)
    atoms_cif = parse_mmcif_ca(cif)
    assert [a.key for a in atoms_pdb] == [("A", 52, ""), ("A", 52, "A"), ("A", 52, "B"), ("A", 53, "")]
    assert atoms_pdb == atoms_cif
    rep = run_diff(pdb, cif)
    assert rep.status == "PASS"
    metrics = {m.name: m.delta for m in rep.metrics}
    assert metrics["matched_residues"] == 4
    assert metrics["aligned_ca_rmsd_angstrom"] == 0.0


def test_mismatched_and_missing_residues_intersection(tmp_path: Path) -> None:
    base_pts = [
        (0.0, 0.0, 0.0),
        (3.8, 0.0, 0.0),
        (6.4, 2.7, 0.5),
        (9.8, 4.1, 1.2),
        (12.9, 2.2, 2.9),
        (16.1, 3.8, 4.1),
    ]
    rot_pts = _rotate_and_translate(base_pts, angle_z=0.9, angle_x=0.5, shift=(10.0, -5.0, 3.0))
    resnames = ["ALA", "GLY", "VAL", "LEU", "ILE", "SER"]

    # Run A has residues 1..5; Run B has residues 2..6 (4 shared, 1 only_in_a, 1 only_in_b)
    pdb_a = tmp_path / "a_part.pdb"
    pdb_a.write_text(
        "".join(
            _pdb_ca_line(i + 1, resnames[i], "A", i + 1, *base_pts[i]) for i in range(5)
        ),
        encoding="utf-8",
    )
    pdb_b = tmp_path / "b_part.pdb"
    pdb_b.write_text(
        "".join(
            _pdb_ca_line(i, resnames[i], "A", i + 1, *rot_pts[i]) for i in range(1, 6)
        ),
        encoding="utf-8",
    )
    rep = run_diff(pdb_a, pdb_b, tol=0.1)
    assert rep.status == "WARN"
    metrics = {m.name: m.delta for m in rep.metrics}
    assert metrics["matched_residues"] == 4
    assert metrics["only_in_a_residues"] == 1
    assert metrics["only_in_b_residues"] == 1
    assert float(metrics["aligned_ca_rmsd_angstrom"]) < 1e-3
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "FG-DIFF-COORD-001"
    assert rep.findings[0].severity.value == "WARN"
    assert "matched=4, only_in_a=1, only_in_b=1" in rep.findings[0].message


def test_fewer_than_three_matched_residues_fails_cleanly(tmp_path: Path) -> None:
    pdb_a = tmp_path / "a_small.pdb"
    pdb_a.write_text(
        _pdb_ca_line(1, "ALA", "A", 1, 0.0, 0.0, 0.0)
        + _pdb_ca_line(2, "GLY", "A", 2, 3.8, 0.0, 0.0)
        + _pdb_ca_line(3, "VAL", "A", 3, 6.4, 2.7, 0.5)
        + _pdb_ca_line(4, "LEU", "A", 4, 9.8, 4.1, 1.2),
        encoding="utf-8",
    )
    # Only 2 residues overlap (A:3 and A:4)
    pdb_b = tmp_path / "b_two_overlap.pdb"
    pdb_b.write_text(
        _pdb_ca_line(1, "VAL", "A", 3, 6.4, 2.7, 0.5)
        + _pdb_ca_line(2, "LEU", "A", 4, 9.8, 4.1, 1.2)
        + _pdb_ca_line(3, "ILE", "A", 5, 12.9, 2.2, 2.9),
        encoding="utf-8",
    )
    rep_two = run_diff(pdb_a, pdb_b)
    assert rep_two.status == "FAIL"
    assert rep_two.exit_code() == 1
    metrics_two = {m.name: m.delta for m in rep_two.metrics}
    assert metrics_two["matched_residues"] == 2
    assert metrics_two["only_in_a_residues"] == 2
    assert metrics_two["only_in_b_residues"] == 1
    assert rep_two.findings[0].rule_id == "FG-DIFF-COORD-001"
    assert rep_two.findings[0].severity.value == "ERROR"

    # Zero overlap (different chain IDs)
    pdb_disjoint = tmp_path / "b_disjoint.pdb"
    pdb_disjoint.write_text(
        _pdb_ca_line(1, "ALA", "B", 1, 0.0, 0.0, 0.0)
        + _pdb_ca_line(2, "GLY", "B", 2, 3.8, 0.0, 0.0)
        + _pdb_ca_line(3, "VAL", "B", 3, 6.4, 2.7, 0.5),
        encoding="utf-8",
    )
    rep_zero = run_diff(pdb_a, pdb_disjoint)
    assert rep_zero.status == "FAIL"
    assert rep_zero.exit_code() == 1
    metrics_zero = {m.name: m.delta for m in rep_zero.metrics}
    assert metrics_zero["matched_residues"] == 0
    assert metrics_zero["only_in_a_residues"] == 4
    assert metrics_zero["only_in_b_residues"] == 3


def test_homomer_chain_swap_warning_vs_heteromer(tmp_path: Path) -> None:
    homomer = tmp_path / "homodimer.pdb"
    homomer.write_text(
        _pdb_ca_line(1, "ALA", "A", 1, 0.0, 0.0, 0.0)
        + _pdb_ca_line(2, "GLY", "A", 2, 3.8, 0.0, 0.0)
        + _pdb_ca_line(3, "VAL", "A", 3, 6.4, 2.7, 0.5)
        + _pdb_ca_line(4, "LEU", "A", 4, 9.8, 4.1, 1.2)
        + _pdb_ca_line(5, "ALA", "B", 1, 20.0, 0.0, 0.0)
        + _pdb_ca_line(6, "GLY", "B", 2, 23.8, 0.0, 0.0)
        + _pdb_ca_line(7, "VAL", "B", 3, 26.4, 2.7, 0.5)
        + _pdb_ca_line(8, "LEU", "B", 4, 29.8, 4.1, 1.2),
        encoding="utf-8",
    )
    rep_homo = run_diff(homomer, homomer)
    assert rep_homo.status == "WARN"
    assert [f.rule_id for f in rep_homo.findings] == ["FG-DIFF-COORD-002"]
    assert "A/B" in rep_homo.findings[0].message

    heteromer = tmp_path / "heterodimer.pdb"
    heteromer.write_text(
        _pdb_ca_line(1, "ALA", "A", 1, 0.0, 0.0, 0.0)
        + _pdb_ca_line(2, "GLY", "A", 2, 3.8, 0.0, 0.0)
        + _pdb_ca_line(3, "VAL", "A", 3, 6.4, 2.7, 0.5)
        + _pdb_ca_line(4, "LEU", "A", 4, 9.8, 4.1, 1.2)
        + _pdb_ca_line(5, "SER", "B", 1, 20.0, 0.0, 0.0)
        + _pdb_ca_line(6, "THR", "B", 2, 23.8, 0.0, 0.0)
        + _pdb_ca_line(7, "ASP", "B", 3, 26.4, 2.7, 0.5)
        + _pdb_ca_line(8, "GLU", "B", 4, 29.8, 4.1, 1.2),
        encoding="utf-8",
    )
    rep_hetero = run_diff(heteromer, heteromer)
    assert rep_hetero.status == "PASS"
    assert rep_hetero.findings == []


def test_pae_compression_and_meta_version_drift(tmp_path: Path) -> None:
    a = _write_json(
        tmp_path / "af3_301.json",
        {
            "metadata": {
                "model_version": "3.0.1",
                "weights_sha256": "deadbeef",
                "seed": 1,
                "xla_cache_hash": "hash_a",
            },
            "pae": [[1.0, 2.0, 22.0, 26.0], [1.5, 1.0, 23.0, 27.0]],
        },
    )
    b = _write_json(
        tmp_path / "af3_304.json",
        {
            "metadata": {
                "model_version": "3.0.4",
                "weights_sha256": "deadbeef",
                "seed": 1,
                "xla_cache_hash": "hash_b",
            },
            "pae": [[6.0, 7.0, 14.0, 16.0], [6.5, 6.0, 15.0, 17.0]],
        },
    )
    rep = run_diff(a, b)
    rids = {f.rule_id for f in rep.findings}
    assert {"FG-DIFF-META-001", "FG-DIFF-PAE-001"}.issubset(rids)
    assert any("middle-compression" in f.message for f in rep.findings)
    assert rep.status == "FAIL"

    # Identical file passes cleanly
    assert run_diff(a, a).status == "PASS"


def test_rank_001_affinity_and_rank_002_pose_inversion(tmp_path: Path) -> None:
    csv_a = tmp_path / "boltz_mw_on.csv"
    csv_a.write_text(
        "target_id,affinity_pred_value,ligand_rmsd\n"
        "t1,-9.5,0.9\n"
        "t2,-8.2,1.4\n"
        "t3,-7.1,2.5\n"
        "t4,-5.9,4.2\n",
        encoding="utf-8",
    )
    csv_b = tmp_path / "boltz_mw_off.csv"
    csv_b.write_text(
        "target_id,affinity_pred_value,ligand_rmsd\n"
        "t1,-6.8,0.9\n"
        "t2,-8.9,1.4\n"
        "t3,-7.9,2.5\n"
        "t4,-5.2,4.2\n",
        encoding="utf-8",
    )
    rep = run_diff(csv_a, csv_b)
    rids = {f.rule_id for f in rep.findings}
    assert "FG-DIFF-RANK-001" in rids
    assert "FG-DIFF-RANK-002" in rids
    assert rep.status == "FAIL"


def test_emb_001_e1_loop_vs_single(tmp_path: Path) -> None:
    single = _write_json(
        tmp_path / "e1_single.json",
        {"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]},
    )
    loop_ok = _write_json(
        tmp_path / "e1_loop_ok.json",
        {"embeddings": [[0.10001, 0.2, 0.3], [0.4, 0.5, 0.6]]},
    )
    loop_bad = _write_json(
        tmp_path / "e1_loop_bad.json",
        {"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.9, -0.2]]},
    )
    assert run_diff(single, loop_ok, tol=1e-4).status == "PASS"
    rep_bad = run_diff(single, loop_bad, tol=1e-4)
    assert rep_bad.status == "FAIL"
    assert [f.rule_id for f in rep_bad.findings] == ["FG-DIFF-EMB-001"]


def test_seq_001_bindcraft_trajectory_divergence(tmp_path: Path) -> None:
    fa_a = tmp_path / "run_a.fasta"
    fa_a.write_text(">design_1\nACDEFGHIK\n>design_2\nLMNPQRSTV\n", encoding="utf-8")
    fa_b = tmp_path / "run_b.fasta"
    fa_b.write_text(">design_1\nACDEFGHIK\n>design_2\nLMNPWRSTV\n", encoding="utf-8")

    assert run_diff(fa_a, fa_a).status == "PASS"
    rep_fail = run_diff(fa_a, fa_b)
    assert rep_fail.status == "FAIL"
    assert [f.rule_id for f in rep_fail.findings] == ["FG-DIFF-SEQ-001"]


def test_sanity_001_evo2_checkpoint_regression(tmp_path: Path) -> None:
    expected = _write_json(
        tmp_path / "evo2_expected.json",
        {"num_layers": 50, "loss": 0.2167, "accuracy": 91.7},
    )
    broken = _write_json(
        tmp_path / "evo2_broken.json",
        {"num_layers": 24, "loss": 1.4043, "accuracy": 25.7},
    )
    assert run_diff(expected, expected).status == "PASS"
    rep = run_diff(expected, broken)
    assert rep.status == "FAIL"
    assert [f.rule_id for f in rep.findings] == [
        "FG-DIFF-SANITY-001",
        "FG-DIFF-SANITY-001",
        "FG-DIFF-SANITY-001",
    ]
