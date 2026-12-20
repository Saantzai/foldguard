# FoldGuard

[![CI](https://github.com/Saantzai/foldguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Saantzai/foldguard/actions/workflows/ci.yml)

**Catch biomolecular folding input traps before burning GPU hours - and detect silent version, PAE, coordinate, embedding, and ranking regressions on CPU in under a second.**

FoldGuard is a pure-Python (`>=3.10`), zero-GPU, zero-NumPy CLI designed for computational biology teams running **AlphaFold 3, Boltz-2, Chai-1/2, OpenFold3, Profluent E1, BindCraft, Evo2, and LigandMPNN**. Every rule is deterministic, CPU-only, verified against pinned upstream schemas or real RCSB structures, and mapped 1-to-1 to a primary-source issue in [RULES.md](RULES.md).

---

## 60-Second Quickstart

Runs natively on **Windows 11 (8 GB RAM, CPU-only)**, Linux, and macOS using only `pyyaml` and `jsonschema`.

### Native Windows 11 (PowerShell)
```powershell
py -3 -m pip install -e ".[dev]"

# 1. Validate unedited official upstream inputs (AF3 v4 JSON, Boltz-2 YAML & FASTA)
foldguard preflight examples\real\af3_kras_g12c_sotorasib.json
foldguard preflight examples\real\boltz2_affinity.yaml
foldguard preflight examples\real\boltz2_prot.fasta --no-path-check

# 2. Diff real RCSB PDB vs mmCIF structures (handles insertion codes, altlocs, homomers)
foldguard diff examples\real\rcsb_2ptn.pdb examples\real\rcsb_2ptn.cif
foldguard diff examples\real\rcsb_1b3a.pdb examples\real\rcsb_1b3a.pdb

# 3. Trigger hard errors on synthetic unit fixtures (AF3 broken schema, PAE compression)
foldguard preflight examples\synthetic\af3_broken.json
foldguard diff examples\synthetic\run_a_af3_301.json examples\synthetic\run_b_af3_304.json

# 4. Run the full CPU test suite (< 5 s, < 200 MB RAM)
pytest -v
```

### Linux / macOS (Bash)
```bash
python3 -m pip install -e ".[dev]"

foldguard preflight examples/real/af3_kras_g12c_sotorasib.json
foldguard preflight examples/real/boltz2_affinity.yaml
foldguard preflight examples/real/boltz2_prot.fasta --no-path-check
foldguard diff examples/real/rcsb_2ptn.pdb examples/real/rcsb_2ptn.cif
foldguard diff examples/real/rcsb_1b3a.pdb examples/real/rcsb_1b3a.pdb
foldguard preflight examples/synthetic/af3_broken.json
foldguard diff examples/synthetic/run_a_af3_301.json examples/synthetic/run_b_af3_304.json --format html --out report.html
pytest -v
```

---

## Real Public Fixtures vs. Synthetic Fixtures

FoldGuard separates real upstream inputs from synthetic negative-test fixtures to avoid circular validation:

- **`examples/real/`** - Unedited public files pulled directly from `google-deepmind/alphafold3`, `jwohlwend/boltz`, and RCSB PDB (`2PTN` PDB+mmCIF with insertion codes `184A`/`188A`/`221A`; `1EJG` with multi-conformer altlocs `A`/`B`/`C`; `1B3A` symmetric homodimer). Full provenance, commit SHAs, and retrieval dates are recorded in [`examples/real/SOURCES.md`](examples/real/SOURCES.md).
- **`examples/synthetic/`** - Hand-crafted fixtures explicitly labeled as synthetic unit tests for negative schema traps, LigandMPNN flag traps, and AF3 `3.0.1 -> 3.0.4` PAE middle-compression ([`examples/synthetic/README.md`](examples/synthetic/README.md)).

---

## Captured CLI Output

### 1. Real RCSB PDB vs. mmCIF with Insertion Codes (`2PTN`, Exit Code `0`)
```text
$ foldguard diff examples/real/rcsb_2ptn.pdb examples/real/rcsb_2ptn.cif
FoldGuard DIFF | Status: PASS | Mode: coord
Target : examples/real/rcsb_2ptn.pdb vs examples/real/rcsb_2ptn.cif
Summary: 0 error(s), 0 warning(s), 0 info

Metrics:
+----------------------------+-------+-------+-------+-----------+-------+
| Metric                     | Run A | Run B | Delta | Threshold | Check |
+----------------------------+-------+-------+-------+-----------+-------+
| matched_residues           | 223   | 223   | 223   | >=3       | PASS  |
| only_in_a_residues         | 0     | 0     | 0     | 0         | PASS  |
| only_in_b_residues         | 0     | 0     | 0     | 0         | PASS  |
| aligned_ca_rmsd_angstrom   | 0.0   | 0.0   | 0.0   | 0.5       | PASS  |
| unaligned_ca_rmsd_angstrom | 0.0   | 0.0   | 0.0   | 0.5       | PASS  |
+----------------------------+-------+-------+-------+-----------+-------+

No issues found.
```

### 2. Real RCSB Homodimer Symmetry Warning (`1B3A`, Exit Code `0` / `1` under `--strict`)
```text
$ foldguard diff examples/real/rcsb_1b3a.pdb examples/real/rcsb_1b3a.pdb
FoldGuard DIFF | Status: WARN | Mode: coord
Target : examples/real/rcsb_1b3a.pdb vs examples/real/rcsb_1b3a.pdb
Summary: 0 error(s), 1 warning(s), 0 info

Metrics:
+----------------------------+-------+-------+-------+-----------+-------+
| Metric                     | Run A | Run B | Delta | Threshold | Check |
+----------------------------+-------+-------+-------+-----------+-------+
| matched_residues           | 134   | 134   | 134   | >=3       | PASS  |
| only_in_a_residues         | 0     | 0     | 0     | 0         | PASS  |
| only_in_b_residues         | 0     | 0     | 0     | 0         | PASS  |
| aligned_ca_rmsd_angstrom   | 0.0   | 0.0   | 0.0   | 0.5       | PASS  |
| unaligned_ca_rmsd_angstrom | 0.0   | 0.0   | 0.0   | 0.5       | PASS  |
+----------------------------+-------+-------+-------+-----------+-------+

Findings:
+-------------------+----------+-----------+----------------------------------------------------------+----------------------------------------------------------+
| Rule ID           | Severity | Location  | Message                                                  | Fix Hint                                                 |
+-------------------+----------+-----------+----------------------------------------------------------+----------------------------------------------------------+
| FG-DIFF-COORD-002 | WARN     | structure | Identical-sequence homomer chain group(s) detected (A... | Identical-sequence homomer chains detected; naive cha... |
+-------------------+----------+-----------+----------------------------------------------------------+----------------------------------------------------------+

Evidence References:
  - FG-DIFF-COORD-002: https://github.com/google-deepmind/alphafold3/issues/772
```

### 3. Synthetic AF3 `3.0.1 -> 3.0.4` PAE Compression & Metadata Drift (Exit Code `1`)
```text
$ foldguard diff examples/synthetic/run_a_af3_301.json examples/synthetic/run_b_af3_304.json
FoldGuard DIFF | Status: FAIL | Mode: meta+pae
Target : examples/synthetic/run_a_af3_301.json vs examples/synthetic/run_b_af3_304.json
Summary: 2 error(s), 1 warning(s), 0 info

Metrics:
+------------------+--------------------+--------------------+---------+--------------+-------+
| Metric           | Run A              | Run B              | Delta   | Threshold    | Check |
+------------------+--------------------+--------------------+---------+--------------+-------+
| model_version    | 3.0.1              | 3.0.4              | changed | identical    | FAIL  |
| xla_cache_hash   | xla_a100_cache_001 | xla_a100_cache_002 | changed | identical    | FAIL  |
| pae_p10          | 0.85               | 4.65               | 3.8     | +/-1.0       | FAIL  |
| pae_p50          | 10.05              | 10.3               | 0.25    | +/-1.0       | PASS  |
| pae_p90          | 27.15              | 19.2               | -7.95   | +/-1.0       | FAIL  |
| pae_iqr          | 22.675             | 12.55              | -10.125 | <=15% shrink | FAIL  |
| pae_max_abs_diff | 0.0                | 8.3                | 8.3     | 1.0          | FAIL  |
+------------------+--------------------+--------------------+---------+--------------+-------+
```

---

## Hash-Based Run Receipts (`seal` -> `verify` -> `badge`)

FoldGuard v0.2.0 adds offline SHA-256 run receipts: hash your raw input/output/metadata bytes alongside every preflight rule status, verify integrity across Linux and Windows, and emit a static status badge. See [`examples/ci/receipt-template.yml`](examples/ci/receipt-template.yml) for a drop-in GitHub Actions workflow template for other labs.

### 60-Second Receipt Demo (Deterministic with `--sealed-at`)

```bash
# 1. Seal an official AF3 input with a fixed UTC timestamp (exit 0)
foldguard seal \
  --input examples/real/af3_kras_g12c_sotorasib.json \
  --sealed-at 2026-12-20T00:00:00Z \
  --out receipt.json

# 2. Verify receipt schema, receipt_hash, and raw input bytes (exit 0: VERIFIED)
foldguard verify receipt.json --input examples/real/af3_kras_g12c_sotorasib.json

# 3. Emit a static shields.io Markdown badge (offline, exit 0)
foldguard badge receipt.json --input examples/real/af3_kras_g12c_sotorasib.json --format md
```

Exact sample output (captured on Linux / Python 3.12.16; `input_sha256` is identical across all OSes, while `receipt_hash` also hashes the informational `environment` block):

```text
$ foldguard seal --input examples/real/af3_kras_g12c_sotorasib.json --sealed-at 2026-12-20T00:00:00Z --out receipt.json
SEALED | Preflight: PASS | Model: af3 | Receipt: receipt.json
  receipt_hash : 8e519f295732db6cadac5634ee37142b184a98dea94ec3d90440f84594879944
  rules        : pass=3 warn=0 fail=0 not_checked=1 not_applicable=18
  input_sha256 : f0715064526e1444e2de8b2ecd8ef34f419841d44979348457ba0ad7a371ec7b (examples/real/af3_kras_g12c_sotorasib.json)

$ foldguard verify receipt.json --input examples/real/af3_kras_g12c_sotorasib.json
VERIFIED | fail=0 warn=0 | receipt=receipt.json
  - receipt_hash intact: 8e519f295732db6cadac5634ee37142b184a98dea94ec3d90440f84594879944
  - artifact input match: f0715064526e1444e2de8b2ecd8ef34f419841d44979348457ba0ad7a371ec7b (728 bytes)

$ foldguard badge receipt.json --input examples/real/af3_kras_g12c_sotorasib.json --format md
![FoldGuard: VERIFIED (0 fail, 0 warn)](https://img.shields.io/badge/FoldGuard-VERIFIED%20%280%20fail%2C%200%20warn%29-brightgreen)
```

> **Note:** `FG-PRE-AF3-004` is `NOT_CHECKED` on raw AF3 input JSON; runtime provenance is only covered when sealing a run manifest.

### What a receipt does NOT prove

- **Not a public-key cryptographic proof:** A receipt is a SHA-256 hash manifest, **not** an asymmetric-key cryptographic attestation. The Python standard library provides no public-key cryptography, so anyone holding the files can produce a valid `receipt_hash`. `receipt_hash` detects accidental corruption and careless edits, **not** deliberate forgery.
- **Requires tamper-evident storage for `receipt_hash`:** A receipt is only trustworthy if its `receipt_hash` is recorded in a tamper-evident place (a git commit, release tag, CI log, or published checksum).
- **Not scientific validity or model accuracy:** Passing `verify` says nothing about whether a folded structure or affinity estimate is biologically right.
- **Not reproducibility of results:** Hashing inputs/outputs does not eliminate upstream GPU/XLA/CUDA non-determinism.
- **Not truthfulness of declared metadata:** Values copied from `--run-meta` (`model_version`, `weights_sha256`, `seed`, `flags`) are self-declared; FoldGuard never verifies that a GPU run actually used those values.
- **What it DOES prove:** Only that the passed artifact files match their recorded SHA-256 byte hashes and that the recorded receipt content has not changed since sealing.

---

## Pre-Registered Campaigns (`campaign init` -> `seal --campaign` -> `campaign verify`)

FoldGuard Layer 3 makes dropped or cherry-picked runs detectable across a multi-run study:

1. Write a `plan.json` listing `campaign_name`, `model`, `model_version`, `weights_sha256`, and every `planned_runs` entry (`run_id`, 64-hex `input_sha256`, `seed`; unique `run_id` values).
2. Run `foldguard campaign init --plan plan.json --out campaign.json` to compute the canonical `campaign_id` (SHA-256 of the canonical plan).
3. Seal each run (including crashed runs without `--output`) with `foldguard seal --input <file> --campaign campaign.json --run-id <id> --out receipts/<id>.json`. This emits a `receipt_version: 2` receipt containing `"campaign": {"campaign_id", "run_id"}` and exits `2` before writing if `run_id` is unknown, the input SHA-256 differs from the plan, or the resolved model differs from `plan.model`.
4. Run `foldguard campaign verify campaign.json --receipts receipts/` to verify that every planned run has exactly one intact receipt whose `campaign_id`, `input_sha256`, `model`, and declared settings (`model_version`, `weights_sha256`, `seed`) match the plan. Any `NOT_DECLARED` setting is listed under `unverified settings` (use `--require-meta` to turn `NOT_DECLARED` into exit `2 INCOMPLETE`; use `--require-outputs` to require `--output` on every run). Other `.json` files in `--receipts` are never silently skipped: a `v1` receipt counts as `EXTRA (3)`, while `campaign.json` itself or an unrelated JSON file is explicitly listed under `other files`.

> Note: `foldguard seal` without `--campaign` behaves identically to v0.2.0 and emits `receipt_version: 1`. `foldguard verify` accepts both `receipt_version` `1` and `2`.

### What campaigns do and do NOT prove

- **Requires prior anchoring:** A campaign catches dropped planned runs **only** if `campaign.json` was anchored (attested, Layer 1) **before** the runs were executed. Without anchoring, a lab can rewrite `plan.json` and regenerate `campaign.json` after the fact.
- **Does not prevent registering a second campaign:** Nothing stops a lab from initializing a brand-new campaign later. However, anchored campaigns are public in the Rekor transparency log under the workflow identity, so a reviewer can search for every campaign that identity registered.
- **Does not detect out-of-band runs:** Runs executed entirely outside FoldGuard leave no trace in `campaign.json` or its receipts.
- **Does not prove biology or GPU provenance:** Folding runs happen on external GPUs; a `COMPLETE` campaign proves only that every pre-registered run has a matching, intact receipt—not model accuracy, scientific validity, or how a structure was produced.

---

## Keyless CI Attestation (Layers 1 + 2: Sigstore & Rekor)

Install the optional extra only when attesting or verifying Sigstore bundles (the core `foldguard` install stays zero-crypto, zero-network):

```bash
pip install "foldguard[attest]"
```

### CI-Only Keyless Signing (`foldguard attest`)

`foldguard attest <file> --bundle <file.sigstore.json>` signs the exact raw bytes of any file (`receipt.json` or `campaign.json`) using GitHub Actions' ambient OIDC token (`permissions: id-token: write`) and records an immutable timestamp in the public Rekor transparency log.

- **CI-only safeguard:** Running `foldguard attest` outside GitHub Actions exits with code `2` (`"attest runs only in CI. Keyless signing from a personal machine publishes the signer's email permanently in the public Rekor log."`).
- **What CI signing proves (and does not prove):** Folding runs execute on GPUs outside GitHub Actions. CI signing proves **which repository workflow** sealed and signed a receipt or campaign manifest and **when** (via Rekor), **not** how the structure was produced on the GPU.

### Exact-Identity Bundle Verification (`foldguard verify-bundle`)

```bash
foldguard verify-bundle receipt.json \
  --bundle receipt.json.sigstore.json \
  --cert-identity "https://github.com/Saantzai/foldguard/.github/workflows/attest.yml@refs/tags/v0.3.0" \
  --cert-oidc-issuer "https://token.actions.githubusercontent.com"
```

- **Exact identity only (no regex):** `verify-bundle` rejects wildcard/regex identity matching because loose patterns can accept signatures from untrusted forks.
- **Identity includes the git ref:** A workflow triggered by tag `v0.3.0` signs as `https://github.com/Saantzai/foldguard/.github/workflows/<workflow>.yml@refs/tags/v0.3.0`, **not** `@refs/heads/main`.
- **Hardcode the expected identity:** Verifiers must hardcode the expected identity (`https://github.com/Saantzai/foldguard/.github/workflows/attest.yml@refs/tags/<tag>`). Never derive it from the environment of the artifact being verified: a fork running this workflow would verify against its own identity and pass.
- **Internal hash pre-check:** When `<file>` is a FoldGuard receipt (`receipt_version` 1 or 2), `verify-bundle` validates its schema and `receipt_hash` first; when `<file>` is `campaign.json`, it validates the schema and recomputes `campaign_id` first.

### Trust Layers (v0.3.0): What Each Layer Stops and Does NOT Stop

> **Important:** **No layer proves the biology, scientific validity, or model accuracy.** Folding runs occur on external GPUs; FoldGuard verifies artifact integrity, preflight compliance, workflow identity, timestamps, and campaign completeness—never that a predicted fold or affinity score is biologically right.

| Layer | Mechanism | What It Stops | What It Does NOT Stop |
| --- | --- | --- | --- |
| **Layer 0: Hash Receipt** (`seal` / `verify`) | Offline SHA-256 manifest (`receipt_hash`) of raw bytes + preflight rules | Accidental corruption, bit rot, careless edits after sealing, silent preflight omissions | Deliberate forgery by anyone holding the files (they can edit and recompute `receipt_hash`); GPU non-determinism; wrong biology |
| **Layer 1: Sigstore Keyless Signing** (`attest` / `verify-bundle`) | Short-lived Fulcio certificate bound to an exact GitHub Actions OIDC workflow identity (repo + workflow path + git ref) | Forged receipts from forks, third parties, or edited files not signed by the exact CI workflow | Compromised repo/workflow with push access; false self-declared `--run-meta`; dishonest external GPU execution; wrong biology |
| **Layer 2: Rekor Transparency Log** (bundled with `attest`) | Append-only public transparency log timestamp & inclusion proof | Backdating a receipt or campaign manifest after results are already known | Registering a new campaign later (though every attested campaign is publicly searchable in Rekor under the workflow identity); wrong biology |
| **Layer 3: Pre-Registered Campaigns** (`campaign init` / `campaign verify`) | Canonical `campaign_id` + `receipt_version: 2` binding + plan-settings enforcement | Silently dropping failed/unflattering planned runs (cherry-picking), swapping inputs/models/declared seeds, or sneaking in extra runs—**when `campaign.json` was attested before the runs** | Rewriting an un-attested plan after the fact; runs executed entirely outside FoldGuard; wrong biology or model accuracy |

---

## CLI Reference & Exit Codes

```text
foldguard preflight <input_file>
  [--model auto|af3|boltz2|chai|openfold3|bindcraft|ligandmpnn|evo2]
  [--format table|json|md|html] [--out <path>] [--strict] [--no-path-check]

foldguard diff <run_a_output> <run_b_output>
  [--tol <float>] [--mode auto|coord|pae|rank|emb|seq|sanity|meta]
  [--format table|json|md|html] [--out <path>] [--strict]

foldguard seal --input <file> [--output <file>] [--run-meta <file>]
  [--model auto|af3|boltz2|chai|openfold3|ligandmpnn|bindcraft|evo2]
  [--no-path-check] [--sealed-at <ISO-8601 UTC>]
  [--campaign <campaign.json> --run-id <id>] --out <receipt.json>

foldguard verify <receipt.json>
  [--input <file>] [--output <file>] [--run-meta <file>]
  [--strict] [--require-meta]

foldguard badge <receipt.json>
  [--input <file>] [--output <file>] [--run-meta <file>]
  [--strict] [--require-meta] [--format md|json]

foldguard campaign init --plan <plan.json> --out <campaign.json>
  [--created-at <ISO-8601 UTC>]

foldguard campaign verify <campaign.json> --receipts <dir>
  [--require-meta] [--require-outputs]

foldguard attest <file> --bundle <file.sigstore.json>

foldguard verify-bundle <file> --bundle <bundle>
  --cert-identity <exact>
  [--cert-oidc-issuer https://token.actions.githubusercontent.com]
```

### Exit Codes: `preflight`, `diff`, `seal`, `campaign init`

| Exit Code | Meaning |
| :---: | --- |
| `0` | Pass - zero `ERROR`/`FAIL` findings (and zero `WARN` under `--strict` for `preflight`/`diff`); for `seal`, receipt written with no `FAIL`; for `campaign init`, `campaign.json` written |
| `1` | Fail - one or more `ERROR`/`FAIL` findings (or `WARN` under `--strict`); for `seal`, receipt is still written recording all `FAIL` findings honestly |
| `2` | Usage / I/O / parse error (missing file, invalid syntax, ambiguous `--model`, invalid plan, unknown `--run-id`, input SHA-256 mismatch, or model mismatch against plan); no receipt/campaign written |

### Exit Codes: `verify` (Precedence: `2 > 1 > 3 > 4 > 0`)

| Exit Code | Status Word | Meaning |
| :---: | --- | --- |
| `0` | `VERIFIED` | Schema valid, `receipt_hash` matches, at least one artifact file passed and all passed files match, no `FAIL` (and no `WARN` under `--strict`) |
| `1` | `MISMATCH` | `receipt_hash` is invalid, or any passed artifact file's SHA-256 differs (or was `null` in the receipt) |
| `2` | `INCOMPLETE` | Receipt missing/unreadable/invalid JSON, schema invalid, passed artifact file not found, or under `--require-meta` any of `model_version` / `weights_sha256` / `seed` is `NOT_DECLARED` |
| `3` | `INTACT_WITH_FINDINGS` | Schema and hashes are intact, but the receipt records `FAIL` (or `WARN` under `--strict`) |
| `4` | `INTACT_UNCHECKED` | Schema and `receipt_hash` are valid, but no artifact file was passed so no file hashes were checked (never prints `VERIFIED`) |

### Exit Codes: `badge`

| Exit Code | Meaning |
| :---: | --- |
| `0` | Badge rendered in `md` or `json` for any of the 5 `verify` statuses (`fail` and `warn` are per-rule counts) |
| `2` | CLI usage error (invalid flags or missing required positional `<receipt.json>`) |

### Exit Codes: `campaign verify` (Precedence: `2 > 1 > 3 > 0`)

| Exit Code | Status Word | Meaning |
| :---: | --- | --- |
| `0` | `COMPLETE` | Every planned run has exactly one intact `receipt_version: 2` receipt matching `campaign_id`, `input_sha256`, `model`, and all declared settings (`model_version`, `weights_sha256`, `seed`); any `NOT_DECLARED` settings are listed under `unverified settings` |
| `1` | `MISMATCH` | Any receipt fails `receipt_hash` or schema check, references another `campaign_id`, or disagrees with the plan on `input_sha256`, `model`, or declared `model_version` / `weights_sha256` / `seed` |
| `2` | `INCOMPLETE` | Any planned run has no receipt (the cherry-picking signal), `campaign.json` / its plan / `--receipts` directory is malformed or missing, `--require-meta` finds `NOT_DECLARED` settings, or `--require-outputs` finds a run sealed without `--output` |
| `3` | `EXTRA` | A receipt exists for a `run_id` not in the plan, two or more receipts share the same `run_id`, or an un-campaigned `v1` receipt is present in `--receipts` |

### Exit Codes: `attest` and `verify-bundle`

| Command | Exit Code | Meaning |
| --- | :---: | --- |
| `attest` | `0` | Bundle written (`write_bytes`, LF line endings) using GitHub Actions ambient OIDC |
| `attest` | `2` | Run outside GitHub Actions CI, optional `sigstore` extra missing (`pip install "foldguard[attest]"`), missing OIDC token, or I/O error |
| `verify-bundle` | `0` | Internal `receipt_hash`/`campaign_id` pre-check (if applicable) and Sigstore bundle verification passed for the exact `--cert-identity` and `--cert-oidc-issuer` |
| `verify-bundle` | `1` | Any verification failure (tampered bytes, failed `receipt_hash`/`campaign_id`, wrong identity/fork/ref, wrong issuer, missing or invalid bundle) |
| `verify-bundle` | `2` | Optional `sigstore` extra missing (`pip install "foldguard[attest]"`) or CLI usage error |

---

## Rule Summary: Hard Errors vs. Advisory Warnings

Full deterministic checks, fix hints, and boundaries live in [RULES.md](RULES.md).

### Hard Errors (Fail CI by Default)

| Rule ID | Model(s) | What It Catches | Primary Evidence |
| --- | --- | --- | --- |
| `FG-PRE-AF3-001` | AlphaFold 3 | Top-level AF3 JSON schema (`name`, `dialect`, `version`, unique `modelSeeds`, `sequences`) | [alphafold3#732](https://github.com/google-deepmind/alphafold3/issues/732) |
| `FG-PRE-AF3-002` | AlphaFold 3 | Duplicate/invalid chain IDs, illegal polymer letters, conflicting `smiles`/`ccdCodes`, mutually exclusive/malformed `userCCD`/`userCCDPath` | [alphafold3#732](https://github.com/google-deepmind/alphafold3/issues/732) |
| `FG-PRE-AF3-003` | AlphaFold 3 | Conflicting inline vs `*Path` MSA fields, missing local MSA/template files, misaligned `queryIndices`/`templateIndices` | [alphafold3#732](https://github.com/google-deepmind/alphafold3/issues/732) |
| `FG-PRE-BOLTZ-001` | Boltz-2 | Boltz-2 YAML & FASTA schema, missing local `msa` paths (honoring `msa: empty`), and dangling `properties[].affinity.binder` references | [boltz#636](https://github.com/jwohlwend/boltz/issues/636) |
| `FG-PRE-CHAI-001` | Chai-1 / Chai-2 | Malformed Chai FASTA headers (`>entity\|name=...`), empty payloads, invalid polymer characters | [chai-lab#426](https://github.com/chaidiscovery/chai-lab/issues/426) |
| `FG-PRE-OF3-001` | OpenFold3 | OpenFold3 `queries`/`chains`/`molecule_type`/sequence/ligand schema validation | [of3p2_technical_report.pdf](https://portal.openfold.io/reports/of3p2_technical_report.pdf) |
| `FG-PRE-MPNN-001` | LigandMPNN / ProteinMPNN | Per-residue bias (`--bias-AA-per-residue` / `--bias_by_res_jsonl`) is not respected under `--model=proteinmpnn` | [LigandMPNN#59](https://github.com/dauparas/LigandMPNN/issues/59) |
| `FG-PRE-EVO2-001` | Evo2 (`evo2_20b`) | Checkpoint manifest layer-count parity failure (e.g., 24 pruned layers vs 50-layer model card) | [evo2#238](https://github.com/ArcInstitute/evo2/issues/238) |
| `FG-DIFF-COORD-001` | PDB / mmCIF | Intersected `(chain_id, resseq, icode)` C-alpha Kabsch RMSD drift (altloc-safe), clean error if `< 3` residues overlap | [alphafold3#772](https://github.com/google-deepmind/alphafold3/issues/772), [chai-lab#426](https://github.com/chaidiscovery/chai-lab/issues/426) |
| `FG-DIFF-META-001` | AlphaFold 3 (general) | Version upgrade on byte-identical `weights_sha256` (`ERROR`) and XLA/JAX/GPU provenance drift on identical `seed` (`WARN`) | [alphafold3#743](https://github.com/google-deepmind/alphafold3/issues/743), [alphafold3#772](https://github.com/google-deepmind/alphafold3/issues/772) |
| `FG-DIFF-PAE-001` | AlphaFold 3 | PAE middle-compression (`p10` rises, `p90` falls, IQR shrinks `>15%`) and quantile/elementwise PAE drift | [alphafold3#743](https://github.com/google-deepmind/alphafold3/issues/743) |
| `FG-DIFF-RANK-001` | Boltz-2, OpenFold3 | Affinity/confidence table Pearson R, Spearman rho, top-k overlap, and max absolute delta regressions | [boltz#636](https://github.com/jwohlwend/boltz/issues/636), [of3p2_technical_report.pdf](https://portal.openfold.io/reports/of3p2_technical_report.pdf) |
| `FG-DIFF-EMB-001` | Profluent E1 | Observed token/sequence embedding divergence between sequential loops and single-sequence runs | [E1#7](https://github.com/Profluent-AI/E1/issues/7) |
| `FG-DIFF-SEQ-001` | BindCraft | FASTA/trajectory sequence mismatch rate and mean Hamming distance on saved-seed replays | [BindCraft#351](https://github.com/martinpacesa/BindCraft/issues/351) |
| `FG-DIFF-SANITY-001` | Evo2 (`evo2_20b`) | Checkpoint layer-count mismatch and sanity loss/accuracy regression gate | [evo2#238](https://github.com/ArcInstitute/evo2/issues/238) |

### Advisory Warnings (`WARN`, Fail Only Under `--strict`)

| Rule ID | Model(s) | What It Flags | Primary Evidence |
| --- | --- | --- | --- |
| `FG-PRE-AF3-004` | AlphaFold 3 | Run manifests without pinned XLA/JAX compilation cache or runtime provenance | [alphafold3#772](https://github.com/google-deepmind/alphafold3/issues/772) |
| `FG-PRE-BOLTZ-002` | Boltz-2 | Affinity prediction requested (benchmark reproducibility contested: R `0.65` reported vs `~0.52` reproduced across users; root cause unverified) | [boltz#636](https://github.com/jwohlwend/boltz/issues/636) |
| `FG-PRE-CHAI-002` | Chai-1 / Chai-2 | `--seed` determinism caveat (~0.65 A RMSD spread across same-config repeats) | [chai-lab#426](https://github.com/chaidiscovery/chai-lab/issues/426) |
| `FG-PRE-OF3-002` | OpenFold3 (`preview2`) | RNA + AMD ROCm/`rocBLASLt` caveat and confidence-only top-1 ligand pose ranking caveat | [of3p2_technical_report.pdf](https://portal.openfold.io/reports/of3p2_technical_report.pdf) |
| `FG-PRE-BINDCRAFT-001` | BindCraft | Saved-seed replay caveat (unseeded ColabDesign mutations: reporter's hypothesis, maintainer concurs, unconfirmed) | [BindCraft#351](https://github.com/martinpacesa/BindCraft/issues/351) |
| `FG-DIFF-COORD-002` | Symmetric multimers | Identical-sequence homomer chains detected (naive chain-ID Kabsch RMSD caveat) | RCSB `1B3A`, [alphafold3#772](https://github.com/google-deepmind/alphafold3/issues/772) |
| `FG-DIFF-RANK-002` | OpenFold3 (`preview2`) | Top-1 pose ranking inversion (highest confidence disagrees with oracle RMSD/quality or flips) | [of3p2_technical_report.pdf](https://portal.openfold.io/reports/of3p2_technical_report.pdf) |

---

## Known Limitations & When Not to Trust This Tool

Do **not** treat a green `foldguard` exit code as proof that a structure prediction is scientifically valid or that a GPU job will succeed. Specifically:

1. **No symmetry-aware chain permutation (homomers / symmetric multimers):**
   `foldguard diff` aligns C-alpha atoms strictly by exact `(chain_id, resseq, icode)` identity. If two runs predict an identical homodimer or homotetramer but swap chain labels (`A <-> B`), naive Kabsch RMSD will report a large false drift. FoldGuard detects identical-sequence chains and emits `FG-DIFF-COORD-002` (`WARN`), but does **not** perform permutation-invariant alignment. For symmetric complexes, verify coordinates with [`US-align`](https://zhanggroup.org/US-align/) or [`OpenStructure`](https://openstructure.org/).

2. **Upstream schema drift (rules are pinned to specific upstream versions):**
   Biomolecular folding repositories evolve quickly and break schemas or CLI defaults without notice. Every FoldGuard rule was verified against a specific upstream commit or release; newer upstream versions may add valid fields FoldGuard does not yet know about, or fix caveats FoldGuard still warns on:

   | Upstream Project | Pinned Version / Commit Verified Against |
   | --- | --- |
   | `google-deepmind/alphafold3` | commit `b66c7137b5f9` (schema `v1`-`v4`, `docs/input.md`, `#732`, `#743`, `#772` opened `2026-10-23`) |
   | `jwohlwend/boltz` | commit `b1ebfc46ecf5` (`examples/*.yaml` & `*.fasta`, issue `#636`) |
   | `chaidiscovery/chai-lab` | `v0.6.1` (issue `#426`) |
   | `OpenFold3` | `OpenFold3-preview2` technical report |
   | `dauparas/LigandMPNN` | issue `#59` |
   | `martinpacesa/BindCraft` | issue `#351` |
   | `Profluent-AI/E1` | issue `#7` |
   | `ArcInstitute/evo2` | issue `#238` (opened `2026-11-24`) |

3. **Static preflight and artifact diffing only (no GPU, kernel, chemistry, or biological validation):**
   - **No GPU memory or runtime checks:** FoldGuard does not import PyTorch, JAX, CUDA, or ROCm. It cannot predict OOM crashes on long complexes, catch driver/XLA/rocBLASLt bugs before execution, or fix upstream GPU inference non-determinism.
   - **No 3D chemical validity or stereochemistry linting:** FoldGuard checks SMILES/CCD field presence and backbone C-alpha RMSD, **not** bond lengths, steric clashes, valence, chirality, or RNA geometry. Use RDKit or PoseBusters for chemical validity.
   - **No biological accuracy judgment:** A `PASS` in `foldguard diff` only means two runs agree within your chosen tolerance `--tol`; two runs can agree perfectly on an equally wrong fold.

See [RULES.md](RULES.md) Part 3 for the complete per-issue scope boundary table and [SPEC.md](SPEC.md) for the architecture specification.
