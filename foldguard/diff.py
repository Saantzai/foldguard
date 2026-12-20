"""Post-run CPU-only numerical, coordinate, PAE, embedding, and metadata diff checks (`FG-DIFF-*`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from foldguard.math_utils import (
    cosine_similarity,
    distribution_stats,
    hamming_distance,
    kabsch_rmsd,
    pearson_r,
    spearman_rho,
    unaligned_rmsd,
)
from foldguard.models import DiffMetric, Finding, FoldGuardUsageError, Report, Severity, make_finding
from foldguard.parsers import load_json, parse_fasta, parse_structure_ca, parse_table

SUPPORTED_MODES = ("auto", "coord", "pae", "rank", "emb", "seq", "sanity", "meta")

_SCORE_COLUMNS = (
    "affinity_pred_value",
    "affinity",
    "affinity_probability_binary",
    "ranking_score",
    "confidence",
    "iptm",
    "ptm",
    "score",
)
_ID_COLUMNS = ("target_id", "sample_id", "design_id", "ligand_id", "id", "name")
_LOWER_IS_BETTER_QUALITY = ("ligand_rmsd", "rmsd", "pose_rmsd")
_HIGHER_IS_BETTER_QUALITY = ("lddt_pli", "dockq", "oracle_score", "true_affinity", "tm_score")
_META_KEYS = (
    "model_version",
    "af3_version",
    "weights_sha256",
    "seed",
    "xla_cache_hash",
    "jax_version",
    "cuda_version",
    "gpu_arch",
)


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _flatten_pae(raw: Any) -> tuple[list[float], tuple[int, ...]]:
    if not isinstance(raw, list) or not raw:
        raise FoldGuardUsageError("PAE field must be a non-empty 1D or 2D list of numbers.")
    if isinstance(raw[0], list):
        rows = len(raw)
        cols = len(raw[0])
        flat: list[float] = []
        for r in raw:
            if not isinstance(r, list) or len(r) != cols:
                raise FoldGuardUsageError("PAE 2D array must be rectangular.")
            for v in r:
                fv = _to_float(v)
                if fv is None:
                    raise FoldGuardUsageError(f"Non-numeric value in PAE matrix: {v!r}.")
                flat.append(fv)
        return flat, (rows, cols)
    flat = []
    for v in raw:
        fv = _to_float(v)
        if fv is None:
            raise FoldGuardUsageError(f"Non-numeric value in PAE list: {v!r}.")
        flat.append(fv)
    return flat, (len(flat),)


def _detect_homomer_groups(atoms: list[Any]) -> list[list[str]]:
    """Return sorted groups of >=2 distinct chain IDs sharing an identical residue sequence (len >= 3)."""
    by_chain: dict[str, list[str]] = {}
    for atom in atoms:
        by_chain.setdefault(atom.chain_id, []).append(atom.resname)

    seq_to_chains: dict[tuple[str, ...], list[str]] = {}
    for cid, seq in by_chain.items():
        if len(seq) >= 3 and all(seq):
            seq_to_chains.setdefault(tuple(seq), []).append(cid)

    return [sorted(cids) for cids in seq_to_chains.values() if len(cids) >= 2]


def _diff_coord(
    path_a: Path,
    path_b: Path,
    tol: float | None,
    findings: list[Finding],
    metrics: list[DiffMetric],
) -> None:
    threshold = 0.5 if tol is None else tol
    atoms_a = parse_structure_ca(path_a)
    atoms_b = parse_structure_ca(path_b)

    map_a = {a.key: a for a in atoms_a}
    map_b = {b.key: b for b in atoms_b}

    shared_keys = [k for k in map_a if k in map_b]
    only_a = [k for k in map_a if k not in map_b]
    only_b = [k for k in map_b if k not in map_a]

    matched_count = len(shared_keys)
    only_a_count = len(only_a)
    only_b_count = len(only_b)

    metrics.extend(
        [
            DiffMetric(
                name="matched_residues",
                value_a=len(map_a),
                value_b=len(map_b),
                delta=matched_count,
                threshold=">=3",
                passed=matched_count >= 3,
            ),
            DiffMetric(
                name="only_in_a_residues",
                value_a=only_a_count,
                value_b=0,
                delta=only_a_count,
                threshold=0,
                passed=only_a_count == 0,
            ),
            DiffMetric(
                name="only_in_b_residues",
                value_a=0,
                value_b=only_b_count,
                delta=only_b_count,
                threshold=0,
                passed=only_b_count == 0,
            ),
        ]
    )

    if matched_count < 3:
        findings.append(
            make_finding(
                rule_id="FG-DIFF-COORD-001",
                model="general",
                location="structure",
                severity=Severity.ERROR,
                message=(
                    f"Insufficient overlapping C-alpha residues for Kabsch alignment: "
                    f"matched={matched_count}, only_in_a={only_a_count}, only_in_b={only_b_count} "
                    "(minimum 3 shared (chain_id, resseq, icode) residues required)."
                ),
            )
        )
        return

    if only_a_count > 0 or only_b_count > 0:
        findings.append(
            make_finding(
                rule_id="FG-DIFF-COORD-001",
                model="general",
                location="structure",
                severity=Severity.WARN,
                message=(
                    f"Partial residue overlap between structures: matched={matched_count}, "
                    f"only_in_a={only_a_count}, only_in_b={only_b_count}. "
                    "Computing RMSD over intersected (chain_id, resseq, icode) C-alpha keys."
                ),
            )
        )

    matched_a = [map_a[k] for k in shared_keys]
    matched_b = [map_b[k] for k in shared_keys]

    homomer_groups = _detect_homomer_groups(matched_a)
    if homomer_groups:
        groups_desc = "; ".join("/".join(g) for g in homomer_groups)
        findings.append(
            make_finding(
                rule_id="FG-DIFF-COORD-002",
                model="general",
                location="structure",
                severity=Severity.WARN,
                message=(
                    f"Identical-sequence homomer chain group(s) detected ({groups_desc}): "
                    "naive chain-ID-matched Kabsch RMSD may overestimate drift if symmetric chains swapped labels."
                ),
            )
        )

    coords_a = [(a.x, a.y, a.z) for a in matched_a]
    coords_b = [(b.x, b.y, b.z) for b in matched_b]
    aligned = kabsch_rmsd(coords_a, coords_b)
    raw_rmsd = unaligned_rmsd(coords_a, coords_b)
    passed = aligned <= threshold

    metrics.append(
        DiffMetric(
            name="aligned_ca_rmsd_angstrom",
            value_a=0.0,
            value_b=round(aligned, 6),
            delta=round(aligned, 6),
            threshold=threshold,
            passed=passed,
        )
    )
    metrics.append(
        DiffMetric(
            name="unaligned_ca_rmsd_angstrom",
            value_a=0.0,
            value_b=round(raw_rmsd, 6),
            delta=round(raw_rmsd, 6),
            threshold=threshold,
            passed=passed,
        )
    )

    if not passed:
        findings.append(
            make_finding(
                rule_id="FG-DIFF-COORD-001",
                model="general",
                location="CA_backbone",
                severity=Severity.ERROR,
                message=(
                    f"Kabsch-aligned C-alpha RMSD ({aligned:.4f} A) exceeds tolerance "
                    f"({threshold:.4f} A) across {matched_count} matched residues."
                ),
            )
        )


def _extract_meta(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    meta: dict[str, Any] = {}
    if isinstance(obj.get("metadata"), dict):
        meta.update(obj["metadata"])
    for k in _META_KEYS:
        if k in obj and k not in meta:
            meta[k] = obj[k]
    if "af3_version" in meta and "model_version" not in meta:
        meta["model_version"] = meta["af3_version"]
    return meta


def _diff_meta(
    data_a: Any,
    data_b: Any,
    findings: list[Finding],
    metrics: list[DiffMetric],
) -> None:
    meta_a = _extract_meta(data_a)
    meta_b = _extract_meta(data_b)
    if not meta_a and not meta_b:
        return

    ver_a = meta_a.get("model_version")
    ver_b = meta_b.get("model_version")
    sha_a = meta_a.get("weights_sha256")
    sha_b = meta_b.get("weights_sha256")
    seed_a = meta_a.get("seed")
    seed_b = meta_b.get("seed")

    if ver_a is not None or ver_b is not None:
        same_ver = ver_a == ver_b
        metrics.append(
            DiffMetric(
                name="model_version",
                value_a=str(ver_a),
                value_b=str(ver_b),
                delta="same" if same_ver else "changed",
                threshold="identical",
                passed=same_ver,
            )
        )
        if not same_ver and sha_a and sha_b and sha_a == sha_b:
            findings.append(
                make_finding(
                    rule_id="FG-DIFF-META-001",
                    model="af3",
                    location="$.metadata.model_version",
                    severity=Severity.ERROR,
                    message=(
                        f"model_version changed ({ver_a} -> {ver_b}) on byte-identical weights "
                        f"(weights_sha256={sha_a}); downstream score/PAE distributions may shift."
                    ),
                )
            )
        elif not same_ver:
            findings.append(
                make_finding(
                    rule_id="FG-DIFF-META-001",
                    model="general",
                    location="$.metadata.model_version",
                    severity=Severity.WARN,
                    message=f"model_version differs between runs ({ver_a} vs {ver_b}).",
                )
            )

    if seed_a is not None and seed_a == seed_b:
        for env_key in ("xla_cache_hash", "jax_version", "cuda_version", "gpu_arch"):
            va = meta_a.get(env_key)
            vb = meta_b.get(env_key)
            if (va is not None or vb is not None) and va != vb:
                metrics.append(
                    DiffMetric(
                        name=env_key,
                        value_a=str(va),
                        value_b=str(vb),
                        delta="changed",
                        threshold="identical",
                        passed=False,
                    )
                )
                findings.append(
                    make_finding(
                        rule_id="FG-DIFF-META-001",
                        model="af3",
                        location=f"$.metadata.{env_key}",
                        severity=Severity.WARN,
                        message=(
                            f"Runtime field '{env_key}' changed ({va!r} -> {vb!r}) on identical "
                            f"seed={seed_a}; cross-run numerical reproducibility is not guaranteed."
                        ),
                    )
                )


def _diff_pae(
    data_a: Any,
    data_b: Any,
    tol: float | None,
    findings: list[Finding],
    metrics: list[DiffMetric],
) -> None:
    threshold = 1.0 if tol is None else tol
    pae_a_raw = data_a.get("pae") if isinstance(data_a, dict) else None
    pae_b_raw = data_b.get("pae") if isinstance(data_b, dict) else None
    if pae_a_raw is None or pae_b_raw is None:
        raise FoldGuardUsageError("Both JSON files must contain a 'pae' array for PAE diff mode.")

    flat_a, shape_a = _flatten_pae(pae_a_raw)
    flat_b, shape_b = _flatten_pae(pae_b_raw)
    stats_a = distribution_stats(flat_a)
    stats_b = distribution_stats(flat_b)

    dp10 = stats_b["p10"] - stats_a["p10"]
    dp50 = stats_b["p50"] - stats_a["p50"]
    dp90 = stats_b["p90"] - stats_a["p90"]
    iqr_a = stats_a["iqr"]
    iqr_b = stats_b["iqr"]
    iqr_shrink_ratio = ((iqr_a - iqr_b) / iqr_a) if iqr_a > 0 else 0.0

    max_elem_diff: float | None = None
    if shape_a == shape_b:
        max_elem_diff = max(abs(a - b) for a, b in zip(flat_a, flat_b))

    middle_compressed = (dp10 > 0.0 and dp90 < 0.0) and (
        iqr_shrink_ratio > 0.15 or abs(dp10) > threshold or abs(dp90) > threshold
    )
    quantile_exceeded = abs(dp10) > threshold or abs(dp50) > threshold or abs(dp90) > threshold
    elem_exceeded = max_elem_diff is not None and max_elem_diff > threshold

    metrics.extend(
        [
            DiffMetric("pae_p10", round(stats_a["p10"], 4), round(stats_b["p10"], 4), round(dp10, 4), f"+/-{threshold}", abs(dp10) <= threshold),
            DiffMetric("pae_p50", round(stats_a["p50"], 4), round(stats_b["p50"], 4), round(dp50, 4), f"+/-{threshold}", abs(dp50) <= threshold),
            DiffMetric("pae_p90", round(stats_a["p90"], 4), round(stats_b["p90"], 4), round(dp90, 4), f"+/-{threshold}", abs(dp90) <= threshold),
            DiffMetric("pae_iqr", round(iqr_a, 4), round(iqr_b, 4), round(iqr_b - iqr_a, 4), "<=15% shrink", iqr_shrink_ratio <= 0.15),
        ]
    )
    if max_elem_diff is not None:
        metrics.append(
            DiffMetric("pae_max_abs_diff", 0.0, round(max_elem_diff, 4), round(max_elem_diff, 4), threshold, not elem_exceeded)
        )

    if middle_compressed:
        findings.append(
            make_finding(
                rule_id="FG-DIFF-PAE-001",
                model="af3",
                location="$.pae",
                message=(
                    f"PAE middle-compression detected (AF3 3.0.1->3.0.4 signature): "
                    f"p10 rose {stats_a['p10']:.2f}->{stats_b['p10']:.2f}, "
                    f"p90 fell {stats_a['p90']:.2f}->{stats_b['p90']:.2f}, "
                    f"IQR shrank {iqr_shrink_ratio * 100:.1f}% ({iqr_a:.2f}->{iqr_b:.2f})."
                ),
            )
        )
    elif quantile_exceeded or elem_exceeded:
        findings.append(
            make_finding(
                rule_id="FG-DIFF-PAE-001",
                model="af3",
                location="$.pae",
                message=(
                    f"PAE distribution drift exceeds tolerance ({threshold}): "
                    f"dp10={dp10:+.3f}, dp50={dp50:+.3f}, dp90={dp90:+.3f}"
                    + (f", max_abs_diff={max_elem_diff:.3f}." if max_elem_diff is not None else ".")
                ),
            )
        )


def _extract_rank_rows(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    if isinstance(obj, dict):
        for key in ("predictions", "samples", "rows", "results"):
            if isinstance(obj.get(key), list):
                return [r for r in obj[key] if isinstance(r, dict)]
    return []


def _diff_rank_rows(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    tol: float | None,
    findings: list[Finding],
    metrics: list[DiffMetric],
) -> None:
    threshold = 0.05 if tol is None else tol
    min_corr = max(0.0, 1.0 - threshold)

    if not rows_a or not rows_b:
        raise FoldGuardUsageError("Ranking diff requires non-empty score rows in both runs.")

    headers_a = list(rows_a[0].keys())
    headers_b = list(rows_b[0].keys())
    common = [h for h in headers_a if h in headers_b]

    id_col = next((c for c in _ID_COLUMNS if c in common), None)
    score_col = next((c for c in _SCORE_COLUMNS if c in common), None)
    if score_col is None:
        # Fall back to first shared numeric column
        for c in common:
            if c == id_col:
                continue
            if _to_float(rows_a[0].get(c)) is not None and _to_float(rows_b[0].get(c)) is not None:
                score_col = c
                break
    if score_col is None:
        raise FoldGuardUsageError("Could not locate a shared numeric score/affinity column.")

    map_a: dict[str, dict[str, Any]] = {}
    map_b: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(rows_a):
        key = str(r[id_col]) if id_col else str(idx)
        map_a[key] = r
    for idx, r in enumerate(rows_b):
        key = str(r[id_col]) if id_col else str(idx)
        map_b[key] = r

    shared_keys = [k for k in map_a.keys() if k in map_b]
    if not shared_keys:
        raise FoldGuardUsageError("No matching sample/target IDs found between run_a and run_b.")

    vals_a: list[float] = []
    vals_b: list[float] = []
    for k in shared_keys:
        fa = _to_float(map_a[k].get(score_col))
        fb = _to_float(map_b[k].get(score_col))
        if fa is None or fb is None:
            raise FoldGuardUsageError(f"Non-numeric '{score_col}' value for ID '{k}'.")
        vals_a.append(fa)
        vals_b.append(fb)

    max_diff = max(abs(a - b) for a, b in zip(vals_a, vals_b))
    pr = pearson_r(vals_a, vals_b)
    sr = spearman_rho(vals_a, vals_b)

    k_top = min(5, len(shared_keys))
    top_a = set(sorted(shared_keys, key=lambda k: _to_float(map_a[k][score_col]) or 0.0, reverse=True)[:k_top])
    top_b = set(sorted(shared_keys, key=lambda k: _to_float(map_b[k][score_col]) or 0.0, reverse=True)[:k_top])
    top_overlap = len(top_a & top_b) / k_top

    metrics.append(
        DiffMetric(f"{score_col}_max_abs_diff", 0.0, round(max_diff, 6), round(max_diff, 6), threshold, max_diff <= threshold)
    )
    if pr is not None:
        metrics.append(
            DiffMetric(f"{score_col}_pearson_r", 1.0, round(pr, 4), round(pr - 1.0, 4), f">={min_corr:.4f}", pr >= min_corr)
        )
    if sr is not None:
        metrics.append(
            DiffMetric(f"{score_col}_spearman_rho", 1.0, round(sr, 4), round(sr - 1.0, 4), f">={min_corr:.4f}", sr >= min_corr)
        )
    metrics.append(
        DiffMetric(f"top_{k_top}_overlap", 1.0, round(top_overlap, 4), round(top_overlap - 1.0, 4), "1.0", top_overlap == 1.0)
    )

    corr_fail = (pr is not None and pr < min_corr) or (sr is not None and sr < min_corr)
    if max_diff > threshold or corr_fail:
        findings.append(
            make_finding(
                rule_id="FG-DIFF-RANK-001",
                model="boltz2",
                location=score_col,
                message=(
                    f"Score/affinity drift on '{score_col}': max_abs_diff={max_diff:.4f} (tol={threshold}), "
                    f"pearson_r={pr if pr is not None else 'n/a'}, spearman_rho={sr if sr is not None else 'n/a'}."
                ),
            )
        )

    # FG-DIFF-RANK-002: Top-1 pose ranking inversion check
    best_conf_a = max(shared_keys, key=lambda k: _to_float(map_a[k][score_col]) or float("-inf"))
    best_conf_b = max(shared_keys, key=lambda k: _to_float(map_b[k][score_col]) or float("-inf"))

    lower_q = next((c for c in _LOWER_IS_BETTER_QUALITY if c in headers_b), None)
    higher_q = next((c for c in _HIGHER_IS_BETTER_QUALITY if c in headers_b), None)

    if lower_q is not None:
        oracle_best = min(shared_keys, key=lambda k: _to_float(map_b[k].get(lower_q)) or float("inf"))
        if best_conf_b != oracle_best:
            findings.append(
                make_finding(
                    rule_id="FG-DIFF-RANK-002",
                    model="openfold3",
                    location=f"{score_col} vs {lower_q}",
                    message=(
                        f"Top-1 confidence ranking inversion: highest '{score_col}' sample is '{best_conf_b}' "
                        f"({lower_q}={map_b[best_conf_b].get(lower_q)}), but best pose is '{oracle_best}' "
                        f"({lower_q}={map_b[oracle_best].get(lower_q)})."
                    ),
                )
            )
    elif higher_q is not None:
        oracle_best = max(shared_keys, key=lambda k: _to_float(map_b[k].get(higher_q)) or float("-inf"))
        if best_conf_b != oracle_best:
            findings.append(
                make_finding(
                    rule_id="FG-DIFF-RANK-002",
                    model="openfold3",
                    location=f"{score_col} vs {higher_q}",
                    message=(
                        f"Top-1 confidence ranking inversion: highest '{score_col}' sample is '{best_conf_b}' "
                        f"({higher_q}={map_b[best_conf_b].get(higher_q)}), but best pose is '{oracle_best}' "
                        f"({higher_q}={map_b[oracle_best].get(higher_q)})."
                    ),
                )
            )
    elif best_conf_a != best_conf_b:
        findings.append(
            make_finding(
                rule_id="FG-DIFF-RANK-002",
                model="openfold3",
                location=score_col,
                message=(
                    f"Top-1 selected sample flipped between runs on '{score_col}': "
                    f"run_a='{best_conf_a}' vs run_b='{best_conf_b}'."
                ),
            )
        )


def _extract_embeddings_json(obj: Any) -> list[list[float]]:
    raw = obj.get("embeddings") if isinstance(obj, dict) else obj
    if isinstance(raw, dict):
        vectors = [raw[k] for k in sorted(raw.keys())]
    elif isinstance(raw, list):
        vectors = raw
    else:
        raise FoldGuardUsageError("Embeddings JSON must be a 2D list or dict of numeric vectors.")
    if not vectors:
        raise FoldGuardUsageError("Embeddings matrix is empty.")
    matrix: list[list[float]] = []
    for row in vectors:
        if not isinstance(row, list) or not row:
            raise FoldGuardUsageError("Each embedding vector must be a non-empty list of floats.")
        parsed = [_to_float(v) for v in row]
        if any(v is None for v in parsed):
            raise FoldGuardUsageError("Embeddings contain non-numeric entries.")
        matrix.append([float(v) for v in parsed if v is not None])
    return matrix


def _extract_embeddings_table(headers: list[str], rows: list[dict[str, str]]) -> list[list[float]]:
    num_cols = [c for c in headers if c not in _ID_COLUMNS and rows and _to_float(rows[0].get(c)) is not None]
    if not num_cols:
        raise FoldGuardUsageError("No numeric embedding columns found in table.")
    matrix: list[list[float]] = []
    for r in rows:
        vec: list[float] = []
        for c in num_cols:
            fv = _to_float(r.get(c))
            if fv is None:
                raise FoldGuardUsageError(f"Non-numeric embedding entry in column '{c}'.")
            vec.append(fv)
        matrix.append(vec)
    return matrix


def _diff_embeddings(
    mat_a: list[list[float]],
    mat_b: list[list[float]],
    tol: float | None,
    findings: list[Finding],
    metrics: list[DiffMetric],
) -> None:
    threshold = 1e-4 if tol is None else tol
    shape_a = (len(mat_a), len(mat_a[0]) if mat_a else 0)
    shape_b = (len(mat_b), len(mat_b[0]) if mat_b else 0)

    if shape_a != shape_b:
        metrics.append(DiffMetric("embedding_shape", str(shape_a), str(shape_b), "mismatch", "equal", False))
        findings.append(
            make_finding(
                rule_id="FG-DIFF-EMB-001",
                model="e1",
                location="embeddings",
                message=f"Embedding matrix shape mismatch: run_a={shape_a} vs run_b={shape_b}.",
            )
        )
        return

    diffs: list[float] = []
    cosines: list[float] = []
    for va, vb in zip(mat_a, mat_b):
        if len(va) != len(vb):
            raise FoldGuardUsageError("Ragged embedding matrix rows.")
        for a, b in zip(va, vb):
            diffs.append(abs(a - b))
        cosines.append(cosine_similarity(va, vb))

    max_diff = max(diffs)
    mean_diff = sum(diffs) / len(diffs)
    min_cos = min(cosines)
    cos_thresh = max(-1.0, 1.0 - threshold)

    passed_diff = max_diff <= threshold
    passed_cos = min_cos >= cos_thresh
    metrics.extend(
        [
            DiffMetric("embedding_max_abs_diff", 0.0, round(max_diff, 8), round(max_diff, 8), threshold, passed_diff),
            DiffMetric("embedding_mean_abs_diff", 0.0, round(mean_diff, 8), round(mean_diff, 8), threshold, mean_diff <= threshold),
            DiffMetric("embedding_min_cosine_sim", 1.0, round(min_cos, 8), round(min_cos - 1.0, 8), f">={cos_thresh}", passed_cos),
        ]
    )

    if not (passed_diff and passed_cos):
        findings.append(
            make_finding(
                rule_id="FG-DIFF-EMB-001",
                model="e1",
                location="embeddings",
                message=(
                    f"Embedding numerical divergence detected: max_abs_diff={max_diff:.6g} "
                    f"(tol={threshold}), min_cosine_sim={min_cos:.6f}."
                ),
            )
        )


def _diff_sequences(
    seqs_a: list[tuple[str, str]],
    seqs_b: list[tuple[str, str]],
    tol: float | None,
    findings: list[Finding],
    metrics: list[DiffMetric],
    seed_note: str = "",
) -> None:
    threshold = 0.0 if tol is None else tol
    if len(seqs_a) != len(seqs_b):
        metrics.append(
            DiffMetric("sequence_count", len(seqs_a), len(seqs_b), len(seqs_b) - len(seqs_a), 0, False)
        )
        findings.append(
            make_finding(
                rule_id="FG-DIFF-SEQ-001",
                model="bindcraft",
                location="sequences",
                message=f"Designed sequence count mismatch: run_a={len(seqs_a)} vs run_b={len(seqs_b)}.",
            )
        )
        return

    mismatches = 0
    hammings: list[int] = []
    for (_, sa), (_, sb) in zip(seqs_a, seqs_b):
        d = hamming_distance(sa, sb)
        hammings.append(d)
        if d > 0:
            mismatches += 1

    mismatch_rate = mismatches / len(seqs_a) if seqs_a else 0.0
    mean_hamming = sum(hammings) / len(hammings) if hammings else 0.0
    passed = mismatch_rate <= threshold

    metrics.extend(
        [
            DiffMetric("sequence_mismatch_rate", 0.0, round(mismatch_rate, 4), round(mismatch_rate, 4), threshold, passed),
            DiffMetric("mean_hamming_distance", 0.0, round(mean_hamming, 4), round(mean_hamming, 4), 0.0, mean_hamming == 0.0),
        ]
    )

    if not passed:
        findings.append(
            make_finding(
                rule_id="FG-DIFF-SEQ-001",
                model="bindcraft",
                location="sequences",
                message=(
                    f"Trajectory sequence divergence{seed_note}: {mismatches}/{len(seqs_a)} sequences "
                    f"differ (mean Hamming distance={mean_hamming:.2f}, mismatch_rate={mismatch_rate:.2%})."
                ),
            )
        )


def _extract_sanity_record(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        if isinstance(obj.get("sanity"), dict):
            return obj["sanity"]
        return obj
    return {}


def _diff_sanity(
    rec_a: dict[str, Any],
    rec_b: dict[str, Any],
    tol: float | None,
    findings: list[Finding],
    metrics: list[DiffMetric],
) -> None:
    loss_tol = 0.05 if tol is None else tol
    acc_tol = 0.02 if tol is None else tol

    layers_a = rec_a.get("num_layers", rec_a.get("actual_num_layers"))
    layers_b = rec_b.get("num_layers", rec_b.get("actual_num_layers"))
    if layers_a is not None and layers_b is not None:
        la = int(float(layers_a))
        lb = int(float(layers_b))
        passed_layers = la == lb
        metrics.append(DiffMetric("num_layers", la, lb, lb - la, 0, passed_layers))
        if not passed_layers:
            findings.append(
                make_finding(
                    rule_id="FG-DIFF-SANITY-001",
                    model="evo2",
                    location="num_layers",
                    message=f"Checkpoint layer count mismatch: reference={la} vs candidate={lb}.",
                )
            )

    loss_a = _to_float(rec_a.get("loss"))
    loss_b = _to_float(rec_b.get("loss"))
    if loss_a is not None and loss_b is not None:
        dloss = loss_b - loss_a
        passed_loss = dloss <= loss_tol
        metrics.append(DiffMetric("sanity_loss", round(loss_a, 4), round(loss_b, 4), round(dloss, 4), f"<={loss_tol}", passed_loss))
        if not passed_loss:
            findings.append(
                make_finding(
                    rule_id="FG-DIFF-SANITY-001",
                    model="evo2",
                    location="loss",
                    message=f"Sanity loss regression: {loss_a:.4f} -> {loss_b:.4f} (+{dloss:.4f}, tol={loss_tol}).",
                )
            )

    acc_a = _to_float(rec_a.get("accuracy"))
    acc_b = _to_float(rec_b.get("accuracy"))
    if acc_a is not None and acc_b is not None:
        # Normalize percentage [0..100] to [0..1] if either value > 1.0
        if acc_a > 1.0 or acc_b > 1.0:
            acc_a /= 100.0
            acc_b /= 100.0
        drop = acc_a - acc_b
        passed_acc = drop <= acc_tol
        metrics.append(DiffMetric("sanity_accuracy", round(acc_a, 4), round(acc_b, 4), round(acc_b - acc_a, 4), f">=-{acc_tol}", passed_acc))
        if not passed_acc:
            findings.append(
                make_finding(
                    rule_id="FG-DIFF-SANITY-001",
                    model="evo2",
                    location="accuracy",
                    message=(
                        f"Sanity accuracy regression: {acc_a * 100:.2f}% -> {acc_b * 100:.2f}% "
                        f"(-{drop * 100:.2f} pp, tol={acc_tol * 100:.2f} pp)."
                    ),
                )
            )


def run_diff(
    path_a: Path,
    path_b: Path,
    tol: float | None = None,
    mode: str = "auto",
    strict: bool = False,
) -> Report:
    """Compare two run outputs on CPU and return a structured regression Report."""
    if mode not in SUPPORTED_MODES:
        raise FoldGuardUsageError(
            f"Unsupported --mode '{mode}'. Choose from: {', '.join(SUPPORTED_MODES)}."
        )

    ext_a = path_a.suffix.lower()
    ext_b = path_b.suffix.lower()
    findings: list[Finding] = []
    metrics: list[DiffMetric] = []
    active_modes: list[str] = []

    struct_exts = {".pdb", ".cif", ".mmcif"}
    fasta_exts = {".fa", ".fasta", ".faa"}
    table_exts = {".csv", ".tsv"}

    if mode == "coord" or (mode == "auto" and ext_a in struct_exts and ext_b in struct_exts):
        active_modes.append("coord")
        _diff_coord(path_a, path_b, tol, findings, metrics)

    elif mode == "seq" and ext_a in fasta_exts and ext_b in fasta_exts:
        active_modes.append("seq")
        _diff_sequences(parse_fasta(path_a), parse_fasta(path_b), tol, findings, metrics)

    elif mode == "auto" and ext_a in fasta_exts and ext_b in fasta_exts:
        active_modes.append("seq")
        _diff_sequences(parse_fasta(path_a), parse_fasta(path_b), tol, findings, metrics)

    elif ext_a == ".json" and ext_b == ".json":
        data_a = load_json(path_a)
        data_b = load_json(path_b)

        if mode == "auto":
            if _extract_meta(data_a) or _extract_meta(data_b):
                active_modes.append("meta")
                _diff_meta(data_a, data_b, findings, metrics)
            if isinstance(data_a, dict) and "pae" in data_a and isinstance(data_b, dict) and "pae" in data_b:
                active_modes.append("pae")
                _diff_pae(data_a, data_b, tol, findings, metrics)
            if (isinstance(data_a, dict) and "embeddings" in data_a) or (
                isinstance(data_a, list) and data_a and isinstance(data_a[0], list)
            ):
                active_modes.append("emb")
                _diff_embeddings(
                    _extract_embeddings_json(data_a), _extract_embeddings_json(data_b), tol, findings, metrics
                )
            if isinstance(data_a, dict) and (
                "loss" in data_a or "accuracy" in data_a or "sanity" in data_a or "num_layers" in data_a
            ):
                active_modes.append("sanity")
                _diff_sanity(_extract_sanity_record(data_a), _extract_sanity_record(data_b), tol, findings, metrics)
            if isinstance(data_a, dict) and ("sequences" in data_a or "designs" in data_a):
                seq_key = "sequences" if "sequences" in data_a else "designs"
                list_a = data_a.get(seq_key, [])
                list_b = data_b.get(seq_key, [])
                if list_a and (isinstance(list_a[0], str) or (isinstance(list_a[0], dict) and "sequence" in list_a[0])):
                    active_modes.append("seq")
                    pa = [(str(i), x["sequence"] if isinstance(x, dict) else str(x)) for i, x in enumerate(list_a)]
                    pb = [(str(i), x["sequence"] if isinstance(x, dict) else str(x)) for i, x in enumerate(list_b)]
                    seed_note = f" (seed={data_a.get('seed')})" if data_a.get("seed") is not None and data_a.get("seed") == data_b.get("seed") else ""
                    _diff_sequences(pa, pb, tol, findings, metrics, seed_note=seed_note)
            if _extract_rank_rows(data_a) and _extract_rank_rows(data_b):
                rows_a = _extract_rank_rows(data_a)
                rows_b = _extract_rank_rows(data_b)
                if any(c in rows_a[0] for c in _SCORE_COLUMNS):
                    active_modes.append("rank")
                    _diff_rank_rows(rows_a, rows_b, tol, findings, metrics)
            if not active_modes:
                raise FoldGuardUsageError(
                    f"Could not auto-detect diff mode for JSON pair '{path_a}' vs '{path_b}'. "
                    "Pass --mode explicitly (pae|rank|emb|seq|sanity|meta)."
                )
        else:
            active_modes.append(mode)
            if mode == "meta":
                _diff_meta(data_a, data_b, findings, metrics)
            elif mode == "pae":
                _diff_pae(data_a, data_b, tol, findings, metrics)
            elif mode == "emb":
                _diff_embeddings(
                    _extract_embeddings_json(data_a), _extract_embeddings_json(data_b), tol, findings, metrics
                )
            elif mode == "rank":
                _diff_rank_rows(_extract_rank_rows(data_a), _extract_rank_rows(data_b), tol, findings, metrics)
            elif mode == "sanity":
                _diff_sanity(_extract_sanity_record(data_a), _extract_sanity_record(data_b), tol, findings, metrics)
            elif mode == "seq":
                seq_key = "sequences" if isinstance(data_a, dict) and "sequences" in data_a else "designs"
                list_a = data_a.get(seq_key, []) if isinstance(data_a, dict) else []
                list_b = data_b.get(seq_key, []) if isinstance(data_b, dict) else []
                pa = [(str(i), x["sequence"] if isinstance(x, dict) else str(x)) for i, x in enumerate(list_a)]
                pb = [(str(i), x["sequence"] if isinstance(x, dict) else str(x)) for i, x in enumerate(list_b)]
                _diff_sequences(pa, pb, tol, findings, metrics)

    elif ext_a in table_exts and ext_b in table_exts:
        headers_a, rows_a = parse_table(path_a)
        headers_b, rows_b = parse_table(path_b)
        header_set = set(headers_a) & set(headers_b)

        resolved = mode
        if mode == "auto":
            if "sequence" in header_set:
                resolved = "seq"
            elif "loss" in header_set or "accuracy" in header_set:
                resolved = "sanity"
            elif any(c in header_set for c in _SCORE_COLUMNS):
                resolved = "rank"
            else:
                resolved = "emb"
        active_modes.append(resolved)

        if resolved == "seq":
            id_col = next((c for c in _ID_COLUMNS if c in header_set), None)
            pa = [(r[id_col] if id_col else str(i), r["sequence"]) for i, r in enumerate(rows_a)]
            pb = [(r[id_col] if id_col else str(i), r["sequence"]) for i, r in enumerate(rows_b)]
            _diff_sequences(pa, pb, tol, findings, metrics)
        elif resolved == "sanity":
            if not rows_a or not rows_b:
                raise FoldGuardUsageError("Sanity CSV/TSV requires at least one data row.")
            _diff_sanity(rows_a[0], rows_b[0], tol, findings, metrics)
        elif resolved == "rank":
            _diff_rank_rows(rows_a, rows_b, tol, findings, metrics)
        elif resolved == "emb":
            _diff_embeddings(
                _extract_embeddings_table(headers_a, rows_a),
                _extract_embeddings_table(headers_b, rows_b),
                tol,
                findings,
                metrics,
            )
        else:
            raise FoldGuardUsageError(f"Mode '{resolved}' is not supported for CSV/TSV tables.")
    else:
        raise FoldGuardUsageError(
            f"Unsupported or mismatched file extensions for diff: '{ext_a}' vs '{ext_b}'."
        )

    report = Report(
        command="diff",
        target=f"{path_a} vs {path_b}",
        detected_mode="+".join(active_modes),
        findings=findings,
        metrics=metrics,
    )
    return report.finalize(strict=strict)
