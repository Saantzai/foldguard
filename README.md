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

## CLI Reference & Exit Codes

```text
foldguard preflight <input_file>
  [--model auto|af3|boltz2|chai|openfold3|bindcraft|ligandmpnn|evo2]
  [--format table|json|md|html] [--out <path>] [--strict] [--no-path-check]

foldguard diff <run_a_output> <run_b_output>
  [--tol <float>] [--mode auto|coord|pae|rank|emb|seq|sanity|meta]
  [--format table|json|md|html] [--out <path>] [--strict]
```

| Exit Code | Meaning |
| :---: | --- |
| `0` | Pass - zero `ERROR` findings (and zero `WARN` when `--strict` is set) |
| `1` | Fail - one or more `ERROR` findings (or `WARN` when `--strict` is set) |
| `2` | Usage / I/O / parse error (missing file, invalid syntax, ambiguous `--model`) |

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
