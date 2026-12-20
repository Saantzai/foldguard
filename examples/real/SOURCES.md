# Real Public Fixtures (`examples/real/`)

All files in this directory are **unedited** copies retrieved directly from official upstream repositories or the RCSB Protein Data Bank on **2026-12-20**. They exist specifically to prevent circular validation against synthetic test fixtures.

| Local File | Upstream Source URL | Upstream Version / Commit / Entry | Date Retrieved | What It Exercises |
| --- | --- | --- | --- | --- |
| `af3_kras_g12c_sotorasib.json` | https://raw.githubusercontent.com/google-deepmind/alphafold3/b66c7137b5f9/examples/kras_g12c_sotorasib.json | `google-deepmind/alphafold3` commit `b66c7137b5f9` (schema `version: 4`, 2026-12-10) | 2026-12-20 | Real AF3 protein + covalent ligand + `bondedAtomPairs` + `description` fields |
| `boltz2_affinity.yaml` | https://raw.githubusercontent.com/jwohlwend/boltz/b1ebfc46ecf5/examples/affinity.yaml | `jwohlwend/boltz` commit `b1ebfc46ecf5` (2026-05-29) | 2026-12-20 | Real Boltz-2 YAML with `properties[].affinity.binder` triggering advisory `FG-PRE-BOLTZ-002` |
| `boltz2_prot.fasta` | https://raw.githubusercontent.com/jwohlwend/boltz/b1ebfc46ecf5/examples/prot.fasta | `jwohlwend/boltz` commit `b1ebfc46ecf5` (2026-05-29) | 2026-12-20 | Real Boltz-2 FASTA (`>A|protein|./examples/msa/seq2.a3m`) — exposed and fixed false-positive Chai auto-detection |
| `rcsb_2ptn.pdb` | https://files.rcsb.org/download/2PTN.pdb | RCSB PDB entry `2PTN` (bovine trypsin, 223 Cα residues incl. insertion codes `184A`, `188A`, `221A`) | 2026-12-20 | Real PDB insertion codes (`icode`) vs mmCIF parity |
| `rcsb_2ptn.cif` | https://files.rcsb.org/download/2PTN.cif | RCSB PDB entry `2PTN` mmCIF | 2026-12-20 | Exposed and fixed silent insertion-code residue drop in `parse_mmcif_ca` (`220` vs `223`) |
| `rcsb_1ejg.pdb` | https://files.rcsb.org/download/1EJG.pdb | RCSB PDB entry `1EJG` (crambin, 0.54 Å, 55 raw Cα records across altlocs `A`/`B`/`C` → 46 unique residues) | 2026-12-20 | Real alternate conformations (`altloc`) deterministic deduplication |
| `rcsb_1b3a.pdb` | https://files.rcsb.org/download/1B3A.pdb | RCSB PDB entry `1B3A` (human RANTES homodimer, identical 67-aa chains `A` & `B`) | 2026-12-20 | Real symmetric homomer triggering chain-swap advisory warning (`FG-DIFF-COORD-002`) |
