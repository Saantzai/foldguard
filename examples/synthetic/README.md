# Synthetic Unit Fixtures (`examples/synthetic/`)

> **Label:** Every file in this directory is a **synthetic fixture** hand-crafted for deterministic unit testing and fast CLI demos of specific `GAP-001` failure modes. For unedited real-world inputs from official upstream repos and RCSB PDB, see [`../real/`](../real/SOURCES.md).

| File | Synthetic Purpose |
| --- | --- |
| `af3_valid.json` | Clean minimal AF3 input (expected `PASS`, exit `0`) |
| `af3_broken.json` | Deliberately broken AF3 input triggering `FG-PRE-AF3-001`, `002`, `003` (exit `1`) |
| `boltz2_affinity_trap.yaml` | Minimal Boltz-2 YAML triggering `FG-PRE-BOLTZ-002` advisory warning |
| `ligandmpnn_trap.yaml` | ProteinMPNN + per-residue bias flag trap triggering `FG-PRE-MPNN-001` (exit `1`) |
| `run_a_af3_301.json` / `run_b_af3_304.json` | Synthetic AF3 3.0.1 vs 3.0.4 PAE compression + identical-weight version bump (`FG-DIFF-PAE-001`, `FG-DIFF-META-001`) |
| `run_a_ca.pdb` / `run_b_ca.pdb` | Synthetic Cα coordinate pair with known rigid rotation + 1.41 Å perturbation (`FG-DIFF-COORD-001`) |
