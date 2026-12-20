# FoldGuard - Engineering Specification (`SPEC.md`)

**FoldGuard** (`v0.3.0`) is an open-source, CPU-only Python 3.10+ CLI that catches biomolecular folding and protein-design input traps before GPU allocation (`foldguard preflight`), detects numerical, structural, PAE, embedding, sequence, and version-regression drift across runs (`foldguard diff`), seals/verifies SHA-256 run receipts (`foldguard seal`, `foldguard verify`, `foldguard badge`), enforces pre-registered campaign completeness (`foldguard campaign`), and optionally provides CI-only Sigstore keyless attestation (`foldguard attest`, `foldguard verify-bundle` via `foldguard[attest]`).

Every rule maps 1-to-1 to primary-source evidence documented in [RULES.md](RULES.md).

---

## 1. Design Constraints & Non-Functional Targets

| Dimension | Hard Constraint |
| --- | --- |
| **Target Environment** | Windows 11 (8 GB RAM, CPU-only), Linux, macOS |
| **Python & Runtime Deps** | Python `>=3.10`; core: stdlib + `pyyaml`, `jsonschema` only (dev: `pytest`; optional `[attest]` extra: `sigstore>=4.0,<5`). Zero PyTorch, JAX, NumPy, RDKit, Docker, or GPU drivers. Core install and core test suite make zero network calls. |
| **Performance Budget** | Single CLI run `<1 s`; full core `pytest` suite `<2 s`; peak memory `<200 MB` RAM. |
| **Cross-Platform Safety** | All file paths use `pathlib.Path`; text I/O uses `encoding="utf-8"`; artifact hashing reads raw bytes (`"rb"`); written JSON files use `write_bytes` with LF (`\n`) line endings; all CLI output is pure ASCII (`cp1252`-safe); `.gitattributes` enforces `-text` on `examples/**` and `foldguard/schemas/**`. |

---

## 2. Repository Layout (`v0.3.0`)

```text
foldguard/
├── .gitattributes                # Enforces -text on examples/** and schemas/** for byte-identical OS checkouts
├── .github/workflows/ci.yml      # Core ubuntu-latest + windows-latest x Python 3.10/3.12 CI matrix (no [attest])
├── .github/workflows/attest.yml  # Tag (v*) & workflow_dispatch CI job testing live Sigstore keyless OIDC
├── RULES.md                      # Evidence-to-rule traceability (Hard Errors vs Advisory Warnings)
├── SPEC.md                       # This engineering specification
├── pyproject.toml                # Package metadata (v0.3.0), core deps, optional [attest], `foldguard` script
├── README.md                     # Quickstart, captured demos, receipts, campaigns, trust layers, limitations
├── foldguard/
│   ├── __init__.py               # Package version (`0.3.0`) & public API exports
│   ├── models.py                 # Finding, Severity, Report, DiffMetric & RULE_REGISTRY (22 rules)
│   ├── parsers.py                # JSON, YAML, FASTA, CSV/TSV, PDB & mmCIF C-alpha parsers (altloc + icode safe)
│   ├── math_utils.py             # Pure-Python Kabsch RMSD (4x4 Jacobi), quantiles, Pearson/Spearman, cosine
│   ├── preflight.py              # Auto-detection & all FG-PRE-* deterministic checks
│   ├── diff.py                   # Auto-detection & all FG-DIFF-* numerical/metadata regression checks
│   ├── render.py                 # table (ASCII), json, md, and standalone html report renderers
│   ├── seal.py                   # `foldguard seal`: raw-byte SHA-256 hashing & canonical receipt_v1/v2 writer
│   ├── verify.py                 # `foldguard verify`: Draft 2020-12 schema (v1/v2), receipt_hash & artifact checker
│   ├── badge.py                  # `foldguard badge`: offline shields.io static badge generator
│   ├── campaign.py               # `foldguard campaign`: pre-registered campaign init & completeness verifier
│   ├── attest.py                 # `foldguard attest` / `verify-bundle`: optional Sigstore keyless CI trust layers
│   ├── cli.py                    # 8-command argparse CLI
│   └── schemas/
│       ├── __init__.py           # Package marker for importlib.resources
│       ├── receipt_v1.json       # Bundled Draft 2020-12 JSON Schema (`urn:foldguard:receipt:v1`)
│       ├── receipt_v2.json       # Bundled Draft 2020-12 JSON Schema (`urn:foldguard:receipt:v2`)
│       ├── campaign_plan_v1.json # Bundled Draft 2020-12 JSON Schema (`urn:foldguard:campaign-plan:v1`)
│       └── campaign_v1.json      # Bundled Draft 2020-12 JSON Schema (`urn:foldguard:campaign:v1`)
├── examples/
│   ├── real/                     # Unedited public AF3, Boltz-2, and RCSB PDB/mmCIF files + SOURCES.md
│   ├── synthetic/                # Hand-crafted negative unit fixtures + README.md
│   └── ci/receipt-template.yml   # Copy-paste GitHub Actions template for labs adopting run receipts
└── tests/
    ├── test_preflight.py         # Unit tests covering all FG-PRE-* rules
    ├── test_diff.py              # Unit tests covering all FG-DIFF-* rules & structural edge cases
    ├── test_cli.py               # End-to-end CLI tests covering real/synthetic fixtures & cp1252 safety
    ├── test_seal_verify.py       # Receipt seal, verify (0/1/2/3/4), badge, canonicalisation & trust-limit tests
    ├── test_campaign.py          # Pre-registered campaign init, v2 sealing, plan enforcement & completeness tests
    └── test_attest.py            # Offline attest/verify-bundle unit tests (mocked Sigstore verifier, zero network)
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
   - End-to-end tests invoking `foldguard preflight` and `foldguard diff` on all `examples/real/` and `examples/synthetic/` fixtures.
   - Verifies exit codes (`0`, `1`, `2`), `--strict`, `--tol`, all 4 output formats (`table`, `json`, `md`, `html`), `--out`, and Windows `cp1252` stdout safety.
4. **`tests/test_seal_verify.py`:**
   - Verifies `seal`, `verify` (all 5 exit codes `0`/`1`/`2`/`3`/`4` and precedence), `badge` (`md`/`json`), canonical hashing, pretty-printed byte determinism, forgery-limit behaviour, and forbidden-word compliance.
5. **`tests/test_campaign.py`:**
   - Verifies `campaign init`, `seal --campaign --run-id` (`receipt_version: 2`, crashed runs without `--output`, rejection of unknown `run_id` / mismatched `input_sha256`), `verify` on v2 receipts, and `campaign verify` across all 4 exit codes (`0`/`1`/`2`/`3`) and precedence (`2 > 1 > 3 > 0`).

---

## 9. Hash-Based Run Receipts (`seal`, `verify`, `badge` - `v0.2.0`)

### 9.1 Receipt Schema (`foldguard/schemas/receipt_v1.json`)

- **Schema ID:** `urn:foldguard:receipt:v1` (JSON Schema Draft 2020-12, validated offline via `jsonschema.Draft202012Validator` with zero remote reference resolution).
- **Top-level required keys (`additionalProperties: false`):**
  - `receipt_version`: constant integer `1`.
  - `model`: resolved model key (`af3`, `boltz2`, `chai`, `openfold3`, `bindcraft`, `ligandmpnn`, `evo2`).
  - `artifacts`: `{input: Artifact, output: Artifact | null, run_meta: Artifact | null}` where each `Artifact` records `{relpath, basename, sha256, size_bytes}`.
    - `relpath` must be a relative POSIX path with no leading `/`, no Windows drive letter (`^[A-Za-z]:`), no backslashes, and no `..` segment (`(^|/)\.\.(/|$)`). If a file lies outside CWD, `seal` falls back to `basename`.
    - `sha256` is computed over raw file bytes (`open(path, "rb")`) without text decoding.
  - `preflight`: `{status, no_path_check, summary, rules, findings}`.
    - `rules` contains **every** `rule_id` in `RULE_REGISTRY` with exactly one status: `PASS`, `WARN`, `FAIL`, `NOT_CHECKED`, or `NOT_APPLICABLE`.
    - All 9 `FG-DIFF-*` rules and all `FG-PRE-*` rules belonging to other models are `NOT_APPLICABLE`.
    - Path-checking rules skipped under `--no-path-check` and conditional manifest/format rules not reached by the input (such as `FG-PRE-AF3-004` on raw AF3 input JSON) are `NOT_CHECKED`.
  - `run_metadata`: `{model_version, weights_sha256, seed, flags}` copied verbatim from `--run-meta`; any undeclared key is `"NOT_DECLARED"` (never guessed or inferred).
  - `environment`: `{foldguard_version, python_version, os, sealed_at_utc}` (informational only; never compared against the verifying machine; `--sealed-at` overrides `sealed_at_utc`).
  - `receipt_hash`: 64-char lowercase hex SHA-256 digest.

### 9.2 Canonicalisation & Byte-Identical Formatting

1. **Hash computation:** Remove `receipt_hash` from the parsed receipt object, serialize to compact canonical JSON UTF-8 bytes via `json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")`, and take `hashlib.sha256(...).hexdigest()`.
2. **Disk formatting:** Write pretty-printed, sorted, ASCII JSON with exactly one trailing LF (`\n`): `json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n"`, written as UTF-8 bytes so two `seal` runs with the same `--sealed-at` produce byte-identical files on Linux and Windows.
3. **Verification:** `foldguard verify` re-parses the receipt JSON and re-canonicalises without `receipt_hash`, so formatting/whitespace never alters hash verification.

### 9.3 Exit Codes & Precedence

- **`foldguard seal`:** `0` = receipt written with no `FAIL`; `1` = receipt written containing >=1 `FAIL` finding (receipt is still written honestly); `2` = usage/I/O error (no receipt written).
- **`foldguard verify` (strict precedence `2 > 1 > 3 > 4 > 0`):**
  - `2 INCOMPLETE`: missing/unreadable/malformed receipt, schema validation error, missing passed artifact (`artifact file not found: <path>`), or under `--require-meta` any of `model_version` / `weights_sha256` / `seed` is `NOT_DECLARED`.
  - `1 MISMATCH`: `receipt_hash` mismatch, or any passed artifact file hash differs (or the receipt recorded `null` for that artifact slot).
  - `3 INTACT_WITH_FINDINGS`: schema and hashes are intact, but the receipt records `FAIL` (or `WARN` under `--strict`).
  - `4 INTACT_UNCHECKED`: schema and `receipt_hash` are valid, but no artifact file was passed; stdout never prints `VERIFIED`.
  - `0 VERIFIED`: schema valid, `receipt_hash` matches, >=1 artifact file passed and all passed files match, no `FAIL` (and no `WARN` under `--strict`).
- **`foldguard badge`:** Runs `verify` internally with the same flags, renders a static offline shields.io badge (`md` or `json`) whose status word equals `verify`'s status word plus rule `fail` and `warn` counts, and exits `0` on any rendered badge (`2` only on CLI usage error).

### 9.4 Trust Model & What a receipt does NOT prove

- **Hash manifest, not asymmetric-key cryptography:** Python's standard library has no public-key cryptography. Anyone holding the receipt and files can edit a field and recompute a matching `receipt_hash`. Therefore, `receipt_hash` detects accidental corruption and careless edits, **not** deliberate forgery.
- **Tamper-evident anchoring:** Trust in a receipt requires anchoring its `receipt_hash` in an external tamper-evident store (a git commit, release tag, CI log, or published checksum).
- **What a receipt does NOT prove:**
  - It does **not** prove scientific validity or biological correctness.
  - It does **not** prove model accuracy.
  - It does **not** prove reproducibility of GPU/diffusion/XLA results.
  - It does **not** prove that self-declared `run_metadata` values are true.
- **What a receipt DOES prove:** Only that each verified artifact file matches its recorded SHA-256 byte hash and that the recorded receipt content has not changed since sealing.

---

## 10. Pre-Registered Campaigns (Layer 3)

### 10.1 Schemas & Canonical `campaign_id`

- **Plan schema (`foldguard/schemas/campaign_plan_v1.json`, `$id: urn:foldguard:campaign-plan:v1`):** Validates `{campaign_name, model, model_version, weights_sha256, planned_runs: [{run_id, input_sha256 (64-hex), seed (int|str)}]}`. `campaign.py` additionally enforces unique `run_id` values and rejects boolean `seed` values.
- **Campaign manifest (`foldguard/schemas/campaign_v1.json`, `$id: urn:foldguard:campaign:v1`):** Created by `foldguard campaign init --plan <plan.json> --out <campaign.json> [--created-at <ISO-8601 UTC>]`. Computes `campaign_id = sha256(canonical_json_bytes(plan))` and writes `{campaign_version: 1, campaign_id, plan, created_at_utc}` pretty-printed with a single trailing LF via `write_bytes`.
- **Campaign-bound receipt (`foldguard/schemas/receipt_v2.json`, `$id: urn:foldguard:receipt:v2`):** Identical to `receipt_v1.json` except `receipt_version: 2` and an additional required `campaign: {campaign_id, run_id}` object.
  - `foldguard seal` without `--campaign` remains byte-identical to v0.2.0 (`receipt_version: 1`).
  - `foldguard seal --campaign <campaign.json> --run-id <id>` exits `2` without writing if `--campaign`/`--run-id` are unpaired, `campaign.json` is invalid, `run_id` is absent from `planned_runs`, the input file's raw SHA-256 differs from the planned `input_sha256`, or the resolved model differs from `plan.model`. Crashed runs without `--output` remain sealable (`artifacts.output: null`).
  - `foldguard verify` dispatches by `receipt_version` (`1` or `2`).

### 10.2 `foldguard campaign verify` Settings Enforcement, Flags & Exit Codes (Precedence: `2 > 1 > 3 > 0`)

- **Plan settings enforcement per receipt:**
  - `receipt.model` must equal `plan.model` -> otherwise `1 MISMATCH`.
  - `run_metadata.model_version` must equal `plan.model_version`, `run_metadata.weights_sha256` must equal `plan.weights_sha256`, and `run_metadata.seed` must equal that run's planned `seed` (strict type-and-value match). Any declared value that differs -> `1 MISMATCH`.
  - Any `NOT_DECLARED` setting is listed under `unverified settings` in stdout without changing the exit code by default; passing `--require-meta` turns `NOT_DECLARED` into `2 INCOMPLETE`.
- **Output requirement (`--require-outputs`):** By default, crashed/input-only runs sealed without `--output` (`artifacts.output: null`) remain valid (`0 COMPLETE`) and are noted in stdout. Passing `--require-outputs` turns any missing output into `2 INCOMPLETE`.
- **Non-v2 `.json` files in `--receipts` (never silently skipped):**
  - Intact `receipt_version: 1` receipt -> `3 EXTRA` (tampered/invalid v1 receipt -> `1 MISMATCH`).
  - `campaign.json` itself (same path or valid `campaign_v1` copy matching `campaign_id`) -> explicitly listed under `other files` and skipped (does not change exit code).
  - Unrelated valid JSON file (no `receipt_version` key) -> explicitly listed under `other files` and skipped (does not change exit code).
  - Corrupt/unparseable `.json` file or unknown `receipt_version` -> `1 MISMATCH`.
- **Exit codes (`2 > 1 > 3 > 0`):**
  - `2 INCOMPLETE`: Any planned `run_id` has no receipt in `--receipts <dir>`, `campaign.json` / its plan / `--receipts` directory is missing or malformed, `--require-meta` encounters `NOT_DECLARED`, or `--require-outputs` encounters a receipt with `artifacts.output: null`.
  - `1 MISMATCH`: Any receipt fails JSON/schema validation, fails `receipt_hash`, references a different `campaign_id`, or disagrees with the plan on `input_sha256`, `model`, or declared `model_version` / `weights_sha256` / `seed`.
  - `3 EXTRA`: A receipt exists for an unplanned `run_id`, two or more receipts share the same `run_id`, or an un-campaigned `v1` receipt is present in `--receipts`.
  - `0 COMPLETE`: Every planned run has exactly one intact `receipt_version: 2` receipt passing all active checks.
- Output is pure ASCII and lists every missing, mismatched, and extra `run_id`, plus any `unverified settings`, `missing outputs`, and `other files`.

### 10.3 What campaigns do and do NOT prove

- Catches dropped planned runs **only** if `campaign.json` was anchored (attested, Layer 1) **before** the runs. Without prior anchoring, a plan can be rewritten after the fact.
- Does **not** stop a lab from registering a second campaign; however, anchored campaigns are public in Rekor under the workflow identity so a reviewer can search for every campaign that identity registered.
- Does **not** detect runs done entirely outside `foldguard`, and does **not** prove biology, model accuracy, or how a structure was produced on an external GPU.

---

## 11. Keyless CI Attestation (Layers 1 + 2: Sigstore & Rekor)

### 11.1 Optional Extra & Lazy Loading

- Declared in `pyproject.toml` under `[project.optional-dependencies]` as `attest = ["sigstore>=4.0,<5"]`.
- Core `foldguard` remains strictly `pyyaml` + `jsonschema` with zero network calls; `.github/workflows/ci.yml` never installs `[attest]`.
- `foldguard/attest.py` imports `sigstore` lazily inside `_load_sigstore()`. If missing, `attest` and `verify-bundle` exit `2` with the exact hint `pip install "foldguard[attest]"`.

### 11.2 `foldguard attest` (CI-Only Keyless Signing)

```text
foldguard attest <file> --bundle <file.sigstore.json>
```

- Signs the exact raw bytes (`read_bytes()`) of any file (`receipt.json` or `campaign.json`) using Sigstore 4.x (`ClientTrustConfig.production()` -> `SigningContext.from_trust_config(...)` -> `signer.sign_artifact(raw_bytes)`) with GitHub Actions' ambient OIDC token (`detect_credential()`, requires `permissions: id-token: write`).
- Writes the Sigstore bundle JSON via `write_bytes` with a single trailing LF (`\n`).
- **CI-only guard:** Outside GitHub Actions (`GITHUB_ACTIONS != "true"`), exits `2` with:
  `"attest runs only in CI. Keyless signing from a personal machine publishes the signer's email permanently in the public Rekor log."`

### 11.3 `foldguard verify-bundle` (Exact Identity Only)

```text
foldguard verify-bundle <file> --bundle <bundle> \
  --cert-identity <exact> \
  --cert-oidc-issuer https://token.actions.githubusercontent.com
```

- **Exact identity only:** Uses `sigstore.verify.policy.Identity(identity=..., issuer=...)`. No regex option is exposed because loose regexes accept signatures from forks.
- **Git ref is part of the identity:** A run triggered by tag `v0.3.0` signs as `https://github.com/Saantzai/foldguard/.github/workflows/<workflow>.yml@refs/tags/v0.3.0`, not `@refs/heads/main`.
- **Hardcode the expected identity:** Verifiers must hardcode the expected identity (`https://github.com/Saantzai/foldguard/.github/workflows/attest.yml@refs/tags/<tag>`). Never derive it from the environment of the artifact being verified: a fork running this workflow would verify against its own identity and pass.
- **Internal hash pre-check:**
  - If `<file>` is a JSON object with `receipt_version`, `verify_bundle` runs `verify_receipt(file_path)` first and fails (`exit 1`) on `INCOMPLETE` or `MISMATCH` (`receipt_hash` / schema failure).
  - If `<file>` is a JSON object with `campaign_version`, `verify_bundle` runs `load_and_validate_campaign(file_path)` first and fails (`exit 1`) on invalid schema or mismatched `campaign_id`.
- **Exit codes:** `0` (`BUNDLE_VERIFIED`), `1` (`BUNDLE_VERIFICATION_FAILED` on any integrity, identity, issuer, or bundle failure), `2` (missing `[attest]` extra or CLI usage error).

### 11.4 Trust-Layer Summary & Boundaries

**No layer proves the biology, scientific validity, or model accuracy.** Folding runs happen on external GPUs outside GitHub Actions; CI signing proves who sealed and signed a receipt/campaign and when, not how the structure was produced.

| Layer | Mechanism | Stops | Does NOT Stop |
| --- | --- | --- | --- |
| **Layer 0: Hash Receipt** | SHA-256 `receipt_hash` (`seal` / `verify`) | Bit rot, accidental edits, silent preflight omissions | Deliberate forgery by anyone holding the files; GPU non-determinism; wrong biology |
| **Layer 1: Sigstore Keyless Signing** | Fulcio ephemeral cert bound to exact GitHub Actions OIDC identity (`attest` / `verify-bundle`) | Forged receipts from forks, third parties, or post-signing edits | Compromised repo/workflow with push access; false self-declared metadata; dishonest GPU runs; wrong biology |
| **Layer 2: Rekor Transparency Log** | Public append-only log entry & timestamp bundled by `attest` | Backdating a receipt or campaign manifest after results are known | Registering a second campaign later (visible in Rekor under workflow identity); wrong biology |
| **Layer 3: Pre-Registered Campaigns** | Canonical `campaign_id` + `receipt_version: 2` + plan-settings enforcement (`campaign`) | Dropping failed planned runs (cherry-picking), swapping inputs/models/declared seeds, or extra runs—when `campaign.json` is attested before running | Rewriting an un-attested plan after the fact; out-of-band runs outside FoldGuard; wrong biology or model accuracy |
