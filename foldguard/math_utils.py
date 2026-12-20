"""Pure-Python numerical kernels for FoldGuard (zero NumPy/SciPy dependencies)."""

from __future__ import annotations

import math
from typing import Sequence

Point3D = tuple[float, float, float]


def unaligned_rmsd(coords_a: Sequence[Point3D], coords_b: Sequence[Point3D]) -> float:
    """Compute direct root-mean-square deviation between equal-length 3D coordinate lists."""
    n = len(coords_a)
    if n == 0 or n != len(coords_b):
        raise ValueError("Coordinate lists must be non-empty and have equal length.")
    sq_sum = 0.0
    for (ax, ay, az), (bx, by, bz) in zip(coords_a, coords_b):
        dx = ax - bx
        dy = ay - by
        dz = az - bz
        sq_sum += dx * dx + dy * dy + dz * dz
    return math.sqrt(sq_sum / n)


def _jacobi_max_eigenvalue_4x4(mat: list[list[float]], max_sweeps: int = 20) -> float:
    """Return the largest eigenvalue of a real symmetric 4x4 matrix via cyclic Jacobi rotations."""
    a = [row[:] for row in mat]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(4):
            for q in range(p + 1, 4):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < 1e-15:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (
                    -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                )
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0

                for r in range(4):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        a[r][p] = nrp
                        a[p][r] = nrp
                        a[r][q] = nrq
                        a[q][r] = nrq
        if max_off < 1e-13:
            break
    return max(a[0][0], a[1][1], a[2][2], a[3][3])


def kabsch_rmsd(coords_a: Sequence[Point3D], coords_b: Sequence[Point3D]) -> float:
    """Compute optimal proper-rotation Kabsch RMSD using Horn's 4x4 quaternion method.

    Reflection-safe (SO(3) proper rotations only), deterministic, and pure Python.
    """
    n = len(coords_a)
    if n == 0 or n != len(coords_b):
        raise ValueError("Coordinate lists must be non-empty and have equal length.")
    if n == 1:
        return 0.0

    # Center both coordinate sets at their centroids
    mean_ax = sum(p[0] for p in coords_a) / n
    mean_ay = sum(p[1] for p in coords_a) / n
    mean_az = sum(p[2] for p in coords_a) / n

    mean_bx = sum(q[0] for q in coords_b) / n
    mean_by = sum(q[1] for q in coords_b) / n
    mean_bz = sum(q[2] for q in coords_b) / n

    sxx = sxy = sxz = 0.0
    syx = syy = syz = 0.0
    szx = szy = szz = 0.0
    sum_sq = 0.0

    for (ax, ay, az), (bx, by, bz) in zip(coords_a, coords_b):
        px = ax - mean_ax
        py = ay - mean_ay
        pz = az - mean_az
        qx = bx - mean_bx
        qy = by - mean_by
        qz = bz - mean_bz

        sum_sq += px * px + py * py + pz * pz + qx * qx + qy * qy + qz * qz

        sxx += px * qx
        sxy += px * qy
        sxz += px * qz
        syx += py * qx
        syy += py * qy
        syz += py * qz
        szx += pz * qx
        szy += pz * qy
        szz += pz * qz

    # Symmetric 4x4 Horn / Davenport matrix N
    n00 = sxx + syy + szz
    n01 = syz - szy
    n02 = szx - sxz
    n03 = sxy - syx
    n11 = sxx - syy - szz
    n12 = sxy + syx
    n13 = szx + sxz
    n22 = -sxx + syy - szz
    n23 = syz + szy
    n33 = -sxx - syy + szz

    horn_mat = [
        [n00, n01, n02, n03],
        [n01, n11, n12, n13],
        [n02, n12, n22, n23],
        [n03, n13, n23, n33],
    ]
    lam_max = _jacobi_max_eigenvalue_4x4(horn_mat)
    msd = max(0.0, (sum_sq - 2.0 * lam_max) / n)
    return math.sqrt(msd)


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Compute linear-interpolated quantile q in [0, 1] from an already-sorted sequence."""
    if not sorted_vals:
        raise ValueError("Cannot compute quantile of empty sequence.")
    if q <= 0.0:
        return float(sorted_vals[0])
    if q >= 1.0:
        return float(sorted_vals[-1])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def distribution_stats(vals: Sequence[float]) -> dict[str, float]:
    """Compute summary quantiles, IQR, mean, and population std for a numeric sequence."""
    if not vals:
        raise ValueError("Cannot compute distribution stats of empty sequence.")
    s = sorted(float(v) for v in vals)
    n = len(s)
    mean = sum(s) / n
    var = sum((v - mean) ** 2 for v in s) / n
    p10 = quantile(s, 0.10)
    p25 = quantile(s, 0.25)
    p50 = quantile(s, 0.50)
    p75 = quantile(s, 0.75)
    p90 = quantile(s, 0.90)
    return {
        "min": s[0],
        "p10": p10,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p90": p90,
        "max": s[-1],
        "iqr": p75 - p25,
        "mean": mean,
        "std": math.sqrt(var),
    }


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute Pearson correlation coefficient; returns None if n < 2 or zero variance."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        num += dx * dy
        dx2 += dx * dx
        dy2 += dy * dy
    denom = math.sqrt(dx2 * dy2)
    if denom == 0.0:
        return None
    return max(-1.0, min(1.0, num / denom))


def _average_ranks(vals: Sequence[float]) -> list[float]:
    """Assign 1-based average ranks handling ties cleanly."""
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(vals)
    i = 0
    n = len(indexed)
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute Spearman rank correlation using average tie ranks."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return pearson_r(_average_ranks(xs), _average_ranks(ys))


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length numeric vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("Vectors must be non-empty and have equal length.")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        na += a * a
        nb += b * b
    denom = math.sqrt(na * nb)
    if denom == 0.0:
        return 1.0 if na == nb else 0.0
    return max(-1.0, min(1.0, dot / denom))


def hamming_distance(seq_a: str, seq_b: str) -> int:
    """Compute Hamming distance between two strings (length diff counts as mismatches)."""
    common = min(len(seq_a), len(seq_b))
    mismatches = sum(1 for i in range(common) if seq_a[i] != seq_b[i])
    return mismatches + abs(len(seq_a) - len(seq_b))
