"""Lightweight, UTF-8 safe parsers for JSON, YAML, FASTA, CSV/TSV, PDB, and mmCIF."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from foldguard.models import FoldGuardUsageError


class AtomRecord(NamedTuple):
    """C-alpha coordinate record keyed by (chain_id, resseq, icode)."""

    chain_id: str
    resseq: int
    icode: str
    resname: str
    altloc: str
    occupancy: float
    x: float
    y: float
    z: float

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.chain_id, self.resseq, self.icode)


def _select_conformer(candidates: list[AtomRecord]) -> AtomRecord:
    """Deterministically pick one altloc conformer: blank > 'A' > highest occupancy > alphabetical."""

    def _rank(atom: AtomRecord) -> tuple[int, float, str]:
        if atom.altloc == "":
            pref = 0
        elif atom.altloc == "A":
            pref = 1
        else:
            pref = 2
        return (pref, -atom.occupancy, atom.altloc)

    return min(candidates, key=_rank)


def _require_file(path: Path) -> Path:
    if not path.exists():
        raise FoldGuardUsageError(f"Input file not found: {path}")
    if not path.is_file():
        raise FoldGuardUsageError(f"Expected a file path, got directory or non-file: {path}")
    return path


def load_json(path: Path) -> Any:
    """Load a UTF-8 JSON file, raising FoldGuardUsageError on syntax/IO issues."""
    _require_file(path)
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text)
    except (OSError, json.JSONDecodeError) as exc:
        raise FoldGuardUsageError(f"Failed to parse JSON '{path}': {exc}") from exc


def load_yaml(path: Path) -> Any:
    """Load a UTF-8 YAML file safely, raising FoldGuardUsageError on syntax/IO issues."""
    _require_file(path)
    try:
        text = path.read_text(encoding="utf-8")
        return yaml.safe_load(text)
    except (OSError, yaml.YAMLError) as exc:
        raise FoldGuardUsageError(f"Failed to parse YAML '{path}': {exc}") from exc


def load_structured(path: Path) -> Any:
    """Load JSON or YAML based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_json(path)
    if suffix in {".yaml", ".yml"}:
        return load_yaml(path)
    raise FoldGuardUsageError(f"Unsupported structured format '{suffix}' for '{path}'.")


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    """Parse FASTA into a list of (header, sequence) tuples (header excludes leading '>')."""
    _require_file(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FoldGuardUsageError(f"Failed to read FASTA '{path}': {exc}") from exc

    records: list[tuple[str, str]] = []
    current_header: str | None = None
    seq_parts: list[str] = []

    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_header is not None:
                records.append((current_header, "".join(seq_parts)))
            current_header = line[1:].strip()
            seq_parts = []
        else:
            if current_header is None:
                raise FoldGuardUsageError(
                    f"Malformed FASTA '{path}' at line {lineno}: sequence data before '>' header."
                )
            seq_parts.append(line)

    if current_header is not None:
        records.append((current_header, "".join(seq_parts)))

    if not records:
        raise FoldGuardUsageError(f"Empty FASTA file: '{path}'.")
    return records


def parse_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Parse CSV or TSV into (headers, list-of-row-dicts)."""
    _require_file(path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            if not reader.fieldnames:
                raise FoldGuardUsageError(f"Empty or headerless table file: '{path}'.")
            headers = [h.strip() for h in reader.fieldnames if h is not None]
            rows: list[dict[str, str]] = []
            for raw_row in reader:
                row = {
                    (k.strip() if k is not None else ""): (v.strip() if v is not None else "")
                    for k, v in raw_row.items()
                }
                if any(val != "" for val in row.values()):
                    rows.append(row)
    except (OSError, csv.Error) as exc:
        raise FoldGuardUsageError(f"Failed to parse table '{path}': {exc}") from exc

    return headers, rows


def parse_pdb_ca(path: Path) -> list[AtomRecord]:
    """Extract deterministic C-alpha ATOM coordinates from a PDB file (first model only).

    Handles alternate locations (blank > 'A' > highest occupancy > alphabetical) and
    insertion codes cleanly by keying residues on (chain_id, resseq, icode).
    """
    _require_file(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FoldGuardUsageError(f"Failed to read PDB '{path}': {exc}") from exc

    grouped: dict[tuple[str, int, str], list[AtomRecord]] = {}
    order: list[tuple[str, int, str]] = []

    for lineno, line in enumerate(lines, start=1):
        if line.startswith("ENDMDL") and order:
            break
        if not line.startswith("ATOM  "):
            continue
        if len(line) < 54:
            raise FoldGuardUsageError(
                f"Malformed PDB ATOM record in '{path}' at line {lineno}: line too short."
            )
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        altloc = line[16:17].strip()
        resname = line[17:20].strip().upper()
        chain_id = line[21:22].strip() or "A"
        raw_resseq = line[22:26].strip()
        icode = line[26:27].strip()
        try:
            resseq = int(raw_resseq)
        except ValueError as exc:
            raise FoldGuardUsageError(
                f"Invalid PDB residue sequence number {raw_resseq!r} in '{path}' at line {lineno}."
            ) from exc
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError as exc:
            raise FoldGuardUsageError(
                f"Invalid PDB coordinates in '{path}' at line {lineno}: {exc}"
            ) from exc
        occ_str = line[54:60].strip() if len(line) >= 60 else ""
        try:
            occupancy = float(occ_str) if occ_str else 1.0
        except ValueError:
            occupancy = 1.0

        rec = AtomRecord(
            chain_id=chain_id,
            resseq=resseq,
            icode=icode,
            resname=resname,
            altloc=altloc,
            occupancy=occupancy,
            x=x,
            y=y,
            z=z,
        )
        if rec.key not in grouped:
            grouped[rec.key] = []
            order.append(rec.key)
        grouped[rec.key].append(rec)

    if not order:
        raise FoldGuardUsageError(f"No C-alpha ATOM records found in PDB '{path}'.")
    return [_select_conformer(grouped[k]) for k in order]


def _tokenize_mmcif_line(line: str) -> list[str]:
    """Tokenize a single mmCIF data line respecting single/double quoted strings."""
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n or line[i] == "#":
            break
        ch = line[i]
        if ch in {"'", '"'}:
            quote = ch
            i += 1
            start = i
            while i < n:
                if line[i] == quote and (i + 1 == n or line[i + 1].isspace()):
                    break
                i += 1
            tokens.append(line[start:i])
            if i < n and line[i] == quote:
                i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def _clean_cif_optional(val: str) -> str:
    s = val.strip()
    return "" if s in {"", ".", "?"} else s


def parse_mmcif_ca(path: Path) -> list[AtomRecord]:
    """Extract deterministic C-alpha ATOM coordinates from an mmCIF `_atom_site` loop (first model).

    Honors `_atom_site.pdbx_PDB_ins_code` (insertion codes) and selects one deterministic
    altloc conformer (blank > 'A' > highest occupancy > alphabetical).
    """
    _require_file(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FoldGuardUsageError(f"Failed to read mmCIF '{path}': {exc}") from exc

    grouped: dict[tuple[str, int, str], list[AtomRecord]] = {}
    order: list[tuple[str, int, str]] = []
    first_model_num: str | None = None

    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped != "loop_":
            i += 1
            continue
        i += 1
        headers: list[str] = []
        while i < n:
            h = lines[i].strip()
            if not h or h.startswith("#"):
                i += 1
                continue
            if h.startswith("_"):
                headers.append(h)
                i += 1
            else:
                break
        if not headers or not all(h.startswith("_atom_site.") for h in headers):
            continue

        col_idx = {name: idx for idx, name in enumerate(headers)}
        required = ("_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z")
        if not all(k in col_idx for k in required):
            raise FoldGuardUsageError(
                f"mmCIF '{path}' _atom_site loop missing Cartn_x/y/z coordinate columns."
            )

        atom_col = col_idx.get("_atom_site.label_atom_id", col_idx.get("_atom_site.auth_atom_id"))
        group_col = col_idx.get("_atom_site.group_PDB")
        chain_col = col_idx.get("_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id"))
        seq_col = col_idx.get("_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id"))
        icode_col = col_idx.get("_atom_site.pdbx_PDB_ins_code")
        comp_col = col_idx.get("_atom_site.label_comp_id", col_idx.get("_atom_site.auth_comp_id"))
        alt_col = col_idx.get("_atom_site.label_alt_id")
        occ_col = col_idx.get("_atom_site.occupancy")
        model_col = col_idx.get("_atom_site.pdbx_PDB_model_num")
        x_col = col_idx["_atom_site.Cartn_x"]
        y_col = col_idx["_atom_site.Cartn_y"]
        z_col = col_idx["_atom_site.Cartn_z"]
        num_cols = len(headers)

        row_buf: list[str] = []
        while i < n:
            raw = lines[i]
            s = raw.strip()
            if not s or s.startswith("#"):
                i += 1
                continue
            if s == "loop_" or s.startswith("_") or s.startswith("data_") or s.startswith("save_"):
                break
            if raw.startswith(";"):
                block = [raw[1:]]
                i += 1
                while i < n and not lines[i].startswith(";"):
                    block.append(lines[i])
                    i += 1
                row_buf.append("\n".join(block).strip())
                i += 1
            else:
                row_buf.extend(_tokenize_mmcif_line(raw))
                i += 1

            while len(row_buf) >= num_cols:
                row = row_buf[:num_cols]
                row_buf = row_buf[num_cols:]

                if group_col is not None and row[group_col] != "ATOM":
                    continue
                if atom_col is not None and row[atom_col] != "CA":
                    continue
                if model_col is not None:
                    mnum = row[model_col]
                    if first_model_num is None:
                        first_model_num = mnum
                    elif mnum != first_model_num:
                        continue

                chain_id = _clean_cif_optional(row[chain_col]) if chain_col is not None else "A"
                if not chain_id:
                    chain_id = "A"
                raw_seq = row[seq_col] if seq_col is not None else str(len(order) + 1)
                try:
                    resseq = int(raw_seq)
                except ValueError as exc:
                    raise FoldGuardUsageError(
                        f"Invalid mmCIF residue sequence number {raw_seq!r} in '{path}'."
                    ) from exc
                icode = _clean_cif_optional(row[icode_col]) if icode_col is not None else ""
                resname = _clean_cif_optional(row[comp_col]).upper() if comp_col is not None else ""
                altloc = _clean_cif_optional(row[alt_col]) if alt_col is not None else ""
                if occ_col is not None:
                    try:
                        occupancy = float(row[occ_col])
                    except ValueError:
                        occupancy = 1.0
                else:
                    occupancy = 1.0

                try:
                    x = float(row[x_col])
                    y = float(row[y_col])
                    z = float(row[z_col])
                except ValueError as exc:
                    raise FoldGuardUsageError(
                        f"Invalid mmCIF coordinates in '{path}': {exc}"
                    ) from exc

                rec = AtomRecord(
                    chain_id=chain_id,
                    resseq=resseq,
                    icode=icode,
                    resname=resname,
                    altloc=altloc,
                    occupancy=occupancy,
                    x=x,
                    y=y,
                    z=z,
                )
                if rec.key not in grouped:
                    grouped[rec.key] = []
                    order.append(rec.key)
                grouped[rec.key].append(rec)
        break

    if not order:
        raise FoldGuardUsageError(f"No C-alpha ATOM records found in mmCIF '{path}'.")
    return [_select_conformer(grouped[k]) for k in order]


def parse_structure_ca(path: Path) -> list[AtomRecord]:
    """Dispatch PDB or mmCIF C-alpha parsing based on extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdb":
        return parse_pdb_ca(path)
    if suffix in {".cif", ".mmcif"}:
        return parse_mmcif_ca(path)
    raise FoldGuardUsageError(f"Unsupported structure format '{suffix}' for '{path}'.")
