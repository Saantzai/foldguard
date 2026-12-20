# FoldGuard — Minimal Engineering Specification (`SPEC.md`)

**FoldGuard** is an open-source, CPU-only Python 3.10+ CLI that catches biomolecular folding and protein-design input traps before GPU allocation (`foldguard preflight`) and detects numerical, structural, PAE, embedding, sequence, and version-regression drift across runs (`foldguard diff`).

Every rule maps 1-to-1 to verified `GAP-001` evidence documented in [RULES.md](RULES.md).

---

## 1. Design Constraints & Non-Functional Targets

| Dimension | Hard Constraint |
| --- | --- |
| **Target Environment** | Windows 11 (8 GB RAM, CPU-only), Linux, macOS |
| **Python & Runtime Deps** | Python `>=3.10`; stdlib + `pyyaml`, `jsonschema` only (dev: `pytest`). Zero PyTorch, JAX, NumPy, RDKit, Docker, GPU drivers, or network calls. |
| **Performance Budget** | Single CLI run `<1 s`; full `pytest` suite `<5 s`; peak memory `<200 MB` RAM. |
| **Cross-Platform Safety** | All file paths use `pathlib.Path`; all file I/O specifies `encoding="utf-8"`; default terminal table uses ASCII borders (Windows `cp1252`/PowerShell safe). |
| **Repository Tightness** | **10 core files** (8 Python modules + `pyproject.toml` + `README.md`), plus compact `examples/` and `tests/` directories. |

---

## 2. Exact Repository Layout

```text
foldguard/
├── RULES.md                     # Phase 1: 15/15 GAP-001 evidence-to-rule traceability
├── SPEC.md                      # Phase 2: This engineering specification
├── pyproject.toml               # Core file 1: package metadata, deps, `foldguard` CLI script
├── README.md                    # Core file 2: 60-sec quickstart, real CLI output, citations, non-goals
├── foldguard/
│   ├── __init__.py              # Core file 3: package version & public API exports
│   ├── models.py                # Core file 4: Finding, Severity, Report, DiffMetric & rule registry
│   ├── parsers.py               # Core file 5: JSON, YAML, FASTA, CSV/TSV, PDB & mmCIF Cα parsers
│   ├── math_utils.py            # Core file 6: pure-Python Kabsch RMSD (4x4 Jacobi), quantiles, Pearson/Spearman, cosine
│   ├── preflight.py             # Core file 7: auto-detection & all FG-PRE-* deterministic checks
│   ├── diff.py                  # Core file 8: auto-detection & all FG-DIFF-* numerical/metadata regression checks
│   ├── render.py                # Core file 9: table (ASCII), json, md, and standalone html report renderers
│   └── cli.py                   # Core file 10: 2-command argparse CLI & deterministic exit codes
├── examples/                    # Ready-to-run demo fixtures (<1s total)
│   ├── af3_valid.json           # Clean AF3 input (passes preflight, exit 0)
│   ├── af3_broken.json          # Broken AF3 input (triggers FG-PRE-AF3-001/002/003, exit 1)
│   ├── boltz2_affinity_trap.yaml# Boltz-2 YAML missing MW correction (triggers FG-PRE-BOLTZ-002)
│   ├── ligandmpnn_trap.yaml     # ProteinMPNN + per-residue bias trap (triggers FG-PRE-MPNN-001)
│   ├── run_a_af3_301.json       # AF3 3.0.1 PAE + metadata baseline
│   ├── run_b_af3_304.json       # AF3 3.0.4 compressed PAE + version drift (triggers FG-DIFF-PAE-001 & META-001)
│   ├── run_a_ca.pdb             # Baseline Cα structure
│   └── run_b_ca.pdb             # Drifted Cα structure (triggers FG-DIFF-COORD-001)
└── tests/
    ├── test_preflight.py        # Unit tests covering every FG-PRE-* rule (pass + fail)
    ├── test_diff.py             # Unit tests covering every FG-DIFF-* rule + Kabsch invariance checks
    └── test_cli.py              # Subprocess/CLI tests covering exit codes, formats, --out, Windows paths
```

---

## 3. CLI Specification

Entry point: `foldguard` (installed via `pyproject.toml` `[project.scripts]` and runnable via `python -m foldguard.cli`).

### Command 1: `foldguard preflight`

```text
foldguard preflight <input_file>
  [--model auto|af3|boltz2|chai|openfold3|bindcraft|ligandmpnn|evo2]
  [--format table|json|md|html]
  [--out <path>]
  [--strict]
  [--no-path-check]
```

- **Default flags:** `--model auto`, `--format table`, `--out None` (prints to stdout), `--strict False`, `--no-path-check False`.
- **`auto` model detection rules (deterministic, inspected in order):**
  1. `.fa` / `.fasta` / `.faa` → `chai` (validates Chai FASTA headers & sequences).
  2. JSON/YAML containing explicit `model` / `tool` manifest key (e.g. `af3`, `boltz2`, `chai`, `openfold3`, `bindcraft`, `ligandmpnn`, `evo2`) → routes to that model validator.
  3. JSON with `dialect == "alphafold3"` or `modelSeeds` → `af3`.
  4. JSON/YAML with `queries` dict containing `chains` → `openfold3`.
  5. YAML with `sequences` list containing `{protein|rna|dna|ligand}` + optional `properties` → `boltz2`.
  6. JSON/YAML containing `bias_AA_per_residue` / `bias_by_res_jsonl` / `model_type` matching MPNN → `ligandmpnn`.
  7. JSON/YAML containing `expected_num_layers` / `model_card_layers` / `evo2` → `evo2`.
  8. JSON/YAML containing `starting_seq` / `design_path` / `bindcraft` → `bindcraft`.
  9. If still ambiguous, exits with code `2` and instructs the user to pass `--model <name>`.
- **Supported input formats:** JSON (`.json`), YAML (`.yaml`, `.yml`), FASTA (`.fa`, `.fasta`, `.faa`), plus local `.cif`/`.mmcif`/`.a3m` path existence checks when referenced inside AF3/OpenFold3 manifests (skipped when `--no-path-check` is passed).

### Command 2: `foldguard diff`

```text
foldguard diff <run_a_output> <run_b_output>
  [--tol <float>]
  [--mode auto|coord|pae|rank|emb|seq|sanity|meta]
  [--format table|json|md|html]
  [--out <path>]
  [--strict]
```

- **Default flags:** `--mode auto`, `--format table`, `--out None`, `--strict False`.
- **Default `--tol` per check when omitted** (an explicit `--tol <float>` overrides the primary numerical threshold for the active check):
  - `coord` (`FG-DIFF-COORD-001`): `0.5` Å aligned Cα RMSD
  - `pae` (`FG-DIFF-PAE-001`): `1.0` Å quantile / elementwise shift (and `>15%` IQR middle-compression)
  - `rank` (`FG-DIFF-RANK-001` / `002`): `0.05` max score delta / `0.95` min Pearson & Spearman correlation
  - `emb` (`FG-DIFF-EMB-001`): `1e-4` max abs diff (`1 - tol` min cosine similarity)
  - `seq` (`FG-DIFF-SEQ-001`): `0.0` (any sequence divergence on matching seed fails)
  - `sanity` (`FG-DIFF-SANITY-001`): `0.05` max loss increase / `0.02` max accuracy drop
- **`auto` mode detection rules:**
  1. `.pdb`, `.cif`, `.mmcif` pair → `coord` (`FG-DIFF-COORD-001`).
  2. `.fa`, `.fasta`, `.faa` pair → `seq` (`FG-DIFF-SEQ-001`).
  3. `.json` pair → inspects keys and executes **all applicable** checks:
     - `metadata` / `model_version` / `weights_sha256` / `xla_cache_hash` → `FG-DIFF-META-001`
     - `pae` (2D or 1D numeric list) → `FG-DIFF-PAE-001`
     - `embeddings` (2D numeric list or dict of vectors) → `FG-DIFF-EMB-001`
     - `samples` / `predictions` list with scores/confidence → `FG-DIFF-RANK-001` & `FG-DIFF-RANK-002`
     - `sequences` / `designs` list with sequence strings → `FG-DIFF-SEQ-001`
     - `loss` / `accuracy` / `perplexity` / `num_layers` → `FG-DIFF-SANITY-001`
  4. `.csv`, `.tsv` pair → inspects column headers:
     - `sequence` column → `FG-DIFF-SEQ-001`
     - `loss` or `accuracy` column → `FG-DIFF-SANITY-001`
     - `affinity*` / `ranking_score` / `confidence` / `iptm` / `ptm` columns → `FG-DIFF-RANK-001` & `FG-DIFF-RANK-002`
     - Pure numeric vector columns (`dim_0`, `e0`, etc.) → `FG-DIFF-EMB-001`

---

## 4. Core Data Structures (`foldguard/models.py`)

```python
class Severity(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"

@dataclass(frozen=True)
class Finding:
    rule_id: str          # e.g. "FG-PRE-AF3-002" or "FG-DIFF-PAE-001"
    severity: Severity    # INFO | WARN | ERROR
    model: str            # e.g. "af3", "boltz2", "chai", "general"
    location: str         # JSON path, chain ID, column name, or file path
    message: str          # Crisp, deterministic description of observed issue
    evidence_url: str     # Direct GAP-001 URL from RULES.md
    fix_hint: str         # Actionable remediation from RULES.md

@dataclass(frozen=True)
class DiffMetric:
    name: str             # e.g. "aligned_ca_rmsd_angstrom", "pae_iqr_delta"
    value_a: float | str | None
    value_b: float | str | None
    delta: float | str | None
    threshold: float | str | None
    passed: bool

@dataclass
class Report:
    command: str          # "preflight" | "diff"
    target: str           # Input path or "run_a vs run_b"
    detected_mode: str    # Detected model or diff mode(s)
    status: str           # "PASS" | "WARN" | "FAIL"
    findings: list[Finding]
    metrics: list[DiffMetric]
    summary: dict[str, int]  # {"errors": N, "warnings": M, "info": K}
```

---

## 5. Pure-Python Numerical & Parsing Design (`parsers.py` & `math_utils.py`)

- **PDB Cα parser:** Line-by-line scan for `ATOM` records where atom name (`cols 12:16`) is `"CA"` and altLoc (`col 16`) is `""` or `"A"`; extracts `(chain_id, resseq, x, y, z)`.
- **mmCIF Cα parser:** Lightweight state-machine reader for `loop_` blocks starting with `_atom_site.`; resolves column indices dynamically (`_atom_site.group_PDB`, `_atom_site.label_atom_id`, `_atom_site.auth_asym_id`/`label_asym_id`, `_atom_site.label_seq_id`, `_atom_site.Cartn_x/y/z`, `_atom_site.label_alt_id`) and keeps only `ATOM` + `CA` records. Handles quoted tokens without external chemistry libraries.
- **Kabsch Optimal Alignment (`math_utils.py`):** Uses Horn's quaternion method:
  1. Center point sets `P` and `Q` at their centroids.
  2. Build the 3×3 cross-covariance matrix `H = P^T Q` and assemble the symmetric 4×4 Davenport/Horn matrix `N`.
  3. Find the largest eigenvalue `λ_max` of `N` via cyclic 4×4 Jacobi eigendecomposition (~40 lines of stdlib `math`, converges to `<1e-12` in ≤10 sweeps).
  4. Optimal aligned RMSD is computed directly from `sqrt(max(0.0, (sum(||p_i||^2 + ||q_i||^2) - 2 * λ_max) / n))` — exact, reflection-safe (proper rotations only), zero NumPy required, `<5 ms` for 2,000 residues.
- **Statistics (`math_utils.py`):** Linear-interpolated quantiles (`p10`, `p25`, `p50`, `p75`, `p90`, `IQR`), Pearson R, average-tie-rank Spearman ρ, cosine similarity, and Hamming distance — all pure Python `math` with explicit zero-variance guards.

---

## 6. Deterministic Exit Codes

| Exit Code | Meaning | CI Behavior |
| :---: | --- | --- |
| `0` | **PASS** — Zero `ERROR` findings (and zero `WARN` findings if `--strict` is set). | Green CI gate |
| `1` | **FAIL** — One or more `ERROR` findings (or ≥1 `WARN` finding when `--strict` is set). | Blocks GPU job / release |
| `2` | **USAGE / IO / PARSE ERROR** — Missing file, unreadable/malformed syntax, ambiguous model with no `--model`, or invalid CLI args. | Pipeline misconfiguration |

---

## 7. Report Formats (`foldguard/render.py`)

All four formats serialize the exact same `Report` object:

1. `table` (default): Clean ASCII terminal summary (status header, metrics table if `diff`, findings table with `Rule ID | Severity | Location | Message | Fix Hint`, plus footer with counts and evidence URLs).
2. `json`: Deterministic indented JSON (`sort_keys=False`, UTF-8) suitable for GitHub Actions, Jenkins, or downstream dashboards.
3. `md`: GitHub-Flavored Markdown report ready to post into PR comments or release notes.
4. `html`: Single self-contained HTML5 report with inline minimal CSS (no external CDN links, escaped via `html.escape`, viewable offline in any browser).

When `--out <path>` is provided, writes the formatted report with `UTF-8` encoding (creating parent directories if needed) and prints a 1-line summary to stdout.

---

## 8. Verification Plan (`pytest`)

1. **`tests/test_preflight.py`:** Positive (pass) and negative (fail/warn) tests for all 13 `FG-PRE-*` rules (`AF3-001..004`, `BOLTZ-001..002`, `CHAI-001..002`, `OF3-001..002`, `BINDCRAFT-001`, `MPNN-001`, `EVO2-001`), plus `auto` model detection and `--no-path-check`.
2. **`tests/test_diff.py`:**
   - Unit tests for all 8 `FG-DIFF-*` rules (`COORD-001`, `META-001`, `PAE-001`, `RANK-001`, `RANK-002`, `EMB-001`, `SEQ-001`, `SANITY-001`).
   - Mathematical verification of pure-Python Kabsch RMSD: rigid 3D rotation + translation yields RMSD `< 1e-9` Å; known coordinate perturbation matches analytical RMSD within `1e-6` Å; mmCIF and PDB parsers yield identical coordinates on equivalent structures.
3. **`tests/test_cli.py`:**
   - End-to-end tests invoking `foldguard preflight` and `foldguard diff` on all `examples/` fixtures.
   - Verifies exit codes (`0`, `1`, `2`), `--strict`, `--tol`, all 4 output formats (`table`, `json`, `md`, `html`), `--out` file creation, and runtime `<5 s`.
