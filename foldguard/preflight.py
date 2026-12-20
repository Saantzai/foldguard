"""Static preflight validators (`FG-PRE-*`) for biomolecular folding & design inputs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from foldguard.models import Finding, FoldGuardUsageError, Report, make_finding
from foldguard.parsers import load_structured, parse_fasta

SUPPORTED_MODELS = (
    "auto",
    "af3",
    "boltz2",
    "chai",
    "openfold3",
    "bindcraft",
    "ligandmpnn",
    "evo2",
)

_CHAIN_ID_RE = re.compile(r"^[A-Z0-9]+$")
_PROTEIN_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")
_RNA_ALPHABET = set("ACGU")
_DNA_ALPHABET = set("ACGT")
_POLYMER_ALPHABETS = {
    "protein": _PROTEIN_ALPHABET,
    "rna": _RNA_ALPHABET,
    "dna": _DNA_ALPHABET,
}

_AF3_TOP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["name", "dialect", "version", "modelSeeds", "sequences"],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "dialect": {"const": "alphafold3"},
        "version": {"type": "integer", "minimum": 1},
        "modelSeeds": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"type": "integer"},
        },
        "sequences": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "object"},
        },
    },
}
_AF3_VALIDATOR = Draft202012Validator(_AF3_TOP_SCHEMA)


def _normalize_model_hint(raw: str) -> str | None:
    val = raw.strip().lower().replace("-", "").replace("_", "")
    mapping = {
        "af3": "af3",
        "alphafold3": "af3",
        "boltz": "boltz2",
        "boltz2": "boltz2",
        "chai": "chai",
        "chai1": "chai",
        "chai2": "chai",
        "chailab": "chai",
        "openfold3": "openfold3",
        "of3": "openfold3",
        "of3p2": "openfold3",
        "bindcraft": "bindcraft",
        "ligandmpnn": "ligandmpnn",
        "proteinmpnn": "ligandmpnn",
        "mpnn": "ligandmpnn",
        "evo2": "evo2",
        "evo220b": "evo2",
    }
    return mapping.get(val)


_CHAI_FASTA_ENTITIES = {"protein", "ligand", "rna", "dna"}
_BOLTZ_FASTA_ENTITIES = {"protein", "rna", "dna", "ccd", "smiles"}


def _detect_fasta_model(path: Path) -> str:
    """Distinguish Boltz-2 FASTA (>CHAIN|entity[|msa]) from Chai FASTA (>entity|name=...)."""
    records = parse_fasta(path)
    for header, _ in records:
        if "|" in header:
            parts = [p.strip().lower() for p in header.split("|")]
            if parts[0] in _CHAI_FASTA_ENTITIES:
                return "chai"
            if len(parts) >= 2 and parts[1] in _BOLTZ_FASTA_ENTITIES:
                return "boltz2"
    return "chai"


def detect_model(path: Path, data: Any) -> str:
    """Deterministically detect target model from file extension and structured payload."""
    suffix = path.suffix.lower()
    if suffix in {".fa", ".fasta", ".faa"}:
        return _detect_fasta_model(path)

    if not isinstance(data, dict):
        raise FoldGuardUsageError(
            f"Cannot auto-detect model for '{path}': top-level structure must be a JSON/YAML object. "
            "Pass --model explicitly."
        )

    for key in ("tool", "model", "target_model"):
        raw = data.get(key)
        if isinstance(raw, str):
            hint = _normalize_model_hint(raw)
            if hint:
                return hint

    # Explicit model-family signatures
    if data.get("dialect") == "alphafold3" or "modelSeeds" in data:
        return "af3"
    if "queries" in data and isinstance(data["queries"], dict):
        return "openfold3"
    if any(
        k in data
        for k in (
            "bias_AA_per_residue",
            "bias_by_res_jsonl",
            "bias-AA-per-residue",
            "model_type",
        )
    ):
        return "ligandmpnn"
    if any(k in data for k in ("expected_num_layers", "model_card_layers")) or (
        isinstance(data.get("model_name"), str) and "evo2" in data["model_name"].lower()
    ):
        return "evo2"
    if any(k in data for k in ("starting_seq", "design_path", "binder_lengths", "bindcraft")):
        return "bindcraft"
    if "sequences" in data and isinstance(data["sequences"], list):
        if suffix in {".yaml", ".yml"} or "properties" in data or "affinity_mw_correction" in data:
            return "boltz2"
        return "af3"
    if "cli_args" in data or "runtime" in data:
        cli_text = " ".join(str(x) for x in _cli_args_tokens(data)).lower()
        if "chai" in cli_text:
            return "chai"
        if "boltz" in cli_text or "affinity_mw_correction" in cli_text:
            return "boltz2"
        if "proteinmpnn" in cli_text or "ligandmpnn" in cli_text or "bias" in cli_text:
            return "ligandmpnn"
        if "alphafold3" in cli_text or "xla" in cli_text:
            return "af3"

    raise FoldGuardUsageError(
        f"Unable to auto-detect model for '{path}'. Specify --model "
        "(af3|boltz2|chai|openfold3|bindcraft|ligandmpnn|evo2)."
    )


def _cli_args_tokens(data: dict[str, Any]) -> list[str]:
    cli_args = data.get("cli_args")
    if isinstance(cli_args, list):
        return [str(t) for t in cli_args]
    if isinstance(cli_args, str):
        return cli_args.split()
    return []


def _resolve_local_path(raw_path: str, base_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    candidate = base_dir / p
    return candidate if candidate.exists() else p


def _check_chain_ids(
    raw_id: Any,
    location: str,
    seen_ids: set[str],
    rule_id: str,
    model: str,
    findings: list[Finding],
    strict_alnum: bool = True,
) -> list[str]:
    ids = [raw_id] if isinstance(raw_id, str) else (raw_id if isinstance(raw_id, list) else [])
    if not ids:
        findings.append(
            make_finding(
                rule_id=rule_id,
                model=model,
                location=location,
                message="Missing or empty chain 'id' (must be a non-empty string or list of strings).",
            )
        )
        return []
    valid_ids: list[str] = []
    for cid in ids:
        if not isinstance(cid, str) or not cid.strip():
            findings.append(
                make_finding(
                    rule_id=rule_id,
                    model=model,
                    location=location,
                    message=f"Invalid empty or non-string chain id: {cid!r}.",
                )
            )
            continue
        if strict_alnum and not _CHAIN_ID_RE.match(cid):
            findings.append(
                make_finding(
                    rule_id=rule_id,
                    model=model,
                    location=location,
                    message=f"Chain id '{cid}' must be uppercase alphanumeric ([A-Z0-9]+).",
                )
            )
        if cid in seen_ids:
            findings.append(
                make_finding(
                    rule_id=rule_id,
                    model=model,
                    location=location,
                    message=f"Duplicate chain id '{cid}' declared across multiple entities.",
                )
            )
        else:
            seen_ids.add(cid)
            valid_ids.append(cid)
    return valid_ids


def _validate_polymer_seq(
    seq: Any,
    entity_type: str,
    location: str,
    rule_id: str,
    model: str,
    findings: list[Finding],
) -> str:
    if not isinstance(seq, str) or not seq.strip():
        findings.append(
            make_finding(
                rule_id=rule_id,
                model=model,
                location=location,
                message=f"Missing or empty '{entity_type}' sequence.",
            )
        )
        return ""
    cleaned = seq.strip().upper()
    alphabet = _POLYMER_ALPHABETS[entity_type]
    bad_chars = sorted(set(cleaned) - alphabet)
    if bad_chars:
        findings.append(
            make_finding(
                rule_id=rule_id,
                model=model,
                location=location,
                message=(
                    f"Invalid {entity_type} residue character(s) {bad_chars} "
                    f"(allowed: {''.join(sorted(alphabet))})."
                ),
            )
        )
    return cleaned


def _validate_af3(data: Any, input_path: Path, no_path_check: bool) -> list[Finding]:
    findings: list[Finding] = []
    if not isinstance(data, dict):
        findings.append(
            make_finding(
                rule_id="FG-PRE-AF3-001",
                model="af3",
                location="$",
                message="AlphaFold 3 input must be a JSON object.",
            )
        )
        return findings

    base_dir = input_path.parent
    is_pure_manifest = "sequences" not in data and any(
        k in data for k in ("runtime", "env", "cli_args")
    )

    if not is_pure_manifest:
        # FG-PRE-AF3-001: Top-level JSON schema check
        for err in sorted(_AF3_VALIDATOR.iter_errors(data), key=lambda e: list(e.path)):
            loc = "$." + ".".join(str(p) for p in err.path) if err.path else "$"
            findings.append(
                make_finding(
                    rule_id="FG-PRE-AF3-001",
                    model="af3",
                    location=loc,
                    message=err.message,
                )
            )

        # Top-level userCCD / userCCDPath check (FG-PRE-AF3-002)
        has_user_ccd = data.get("userCCD") is not None
        has_user_ccd_path = data.get("userCCDPath") is not None
        if has_user_ccd and has_user_ccd_path:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-AF3-002",
                    model="af3",
                    location="$.userCCD/userCCDPath",
                    message="Cannot specify both 'userCCD' and 'userCCDPath' (mutually exclusive in AF3).",
                )
            )
        if has_user_ccd:
            uccd = data["userCCD"]
            if not isinstance(uccd, str) or "data_" not in uccd:
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-002",
                        model="af3",
                        location="$.userCCD",
                        message="userCCD must be a non-empty mmCIF string containing a 'data_' header.",
                    )
                )
        if has_user_ccd_path:
            raw_p = data["userCCDPath"]
            if not isinstance(raw_p, str) or not raw_p.strip():
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-002",
                        model="af3",
                        location="$.userCCDPath",
                        message="userCCDPath must be a non-empty file path string.",
                    )
                )
            elif not no_path_check and not _resolve_local_path(raw_p, base_dir).exists():
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-002",
                        model="af3",
                        location="$.userCCDPath",
                        message=f"Referenced local userCCDPath does not exist: '{raw_p}'.",
                    )
                )

        # FG-PRE-AF3-002 & FG-PRE-AF3-003: Entity, ligand, MSA, template consistency
        sequences = data.get("sequences")
        if isinstance(sequences, list):
            seen_ids: set[str] = set()
            valid_entity_keys = {"protein", "rna", "dna", "ligand"}
            for idx, item in enumerate(sequences):
                loc = f"$.sequences[{idx}]"
                if not isinstance(item, dict):
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-AF3-002",
                            model="af3",
                            location=loc,
                            message="Sequence entry must be an object with one entity key.",
                        )
                    )
                    continue
                entity_keys = [k for k in item.keys() if k in valid_entity_keys]
                unknown_keys = [k for k in item.keys() if k not in valid_entity_keys]
                if len(entity_keys) != 1 or unknown_keys:
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-AF3-002",
                            model="af3",
                            location=loc,
                            message=(
                                f"Entry must contain exactly one entity key from {sorted(valid_entity_keys)} "
                                f"(found keys: {sorted(item.keys())})."
                            ),
                        )
                    )
                    continue

                etype = entity_keys[0]
                body = item[etype]
                eloc = f"{loc}.{etype}"
                if not isinstance(body, dict):
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-AF3-002",
                            model="af3",
                            location=eloc,
                            message=f"'{etype}' value must be an object.",
                        )
                    )
                    continue

                _check_chain_ids(
                    body.get("id"), f"{eloc}.id", seen_ids, "FG-PRE-AF3-002", "af3", findings
                )

                if etype in _POLYMER_ALPHABETS:
                    seq = _validate_polymer_seq(
                        body.get("sequence"),
                        etype,
                        f"{eloc}.sequence",
                        "FG-PRE-AF3-002",
                        "af3",
                        findings,
                    )
                    if etype in {"protein", "rna"}:
                        _validate_af3_msa_and_templates(
                            body, seq, eloc, base_dir, no_path_check, findings
                        )
                elif etype == "ligand":
                    has_smiles = body.get("smiles") is not None
                    has_ccd = body.get("ccdCodes") is not None
                    if has_smiles == has_ccd:
                        findings.append(
                            make_finding(
                                rule_id="FG-PRE-AF3-002",
                                model="af3",
                                location=eloc,
                                message="Ligand must specify exclusively 'smiles' or 'ccdCodes' (not both, not neither).",
                            )
                        )
                    elif has_smiles:
                        if not isinstance(body["smiles"], str) or not body["smiles"].strip():
                            findings.append(
                                make_finding(
                                    rule_id="FG-PRE-AF3-002",
                                    model="af3",
                                    location=f"{eloc}.smiles",
                                    message="Ligand 'smiles' must be a non-empty string.",
                                )
                            )
                    elif has_ccd:
                        ccds = body["ccdCodes"]
                        if (
                            not isinstance(ccds, list)
                            or not ccds
                            or not all(isinstance(c, str) and c.strip() for c in ccds)
                        ):
                            findings.append(
                                make_finding(
                                    rule_id="FG-PRE-AF3-002",
                                    model="af3",
                                    location=f"{eloc}.ccdCodes",
                                    message="Ligand 'ccdCodes' must be a non-empty list of strings.",
                                )
                            )

    # FG-PRE-AF3-004: Runtime / XLA cache pinning check when manifest metadata is present
    if any(k in data for k in ("runtime", "env", "cli_args")):
        runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else {}
        env = data.get("env") if isinstance(data.get("env"), dict) else {}
        cli_tokens = _cli_args_tokens(data)

        xla_pinned = bool(
            runtime.get("xla_cache_dir")
            or runtime.get("jax_compilation_cache_dir")
            or env.get("JAX_COMPILATION_CACHE_DIR")
            or env.get("XLA_CACHE_DIR")
            or ("xla_gpu_deterministic_ops" in str(env.get("XLA_FLAGS", "")))
            or any("jax_compilation_cache_dir" in t or "xla_cache" in t for t in cli_tokens)
        )
        if not xla_pinned:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-AF3-004",
                    model="af3",
                    location="$.runtime/env",
                    message=(
                        "AF3 run manifest does not pin an XLA/JAX compilation cache or deterministic "
                        "XLA flags (independent XLA compilations caused >9 A RMSD drift on A100 GPUs)."
                    ),
                )
            )
        required_prov = ("af3_version", "jax_version", "gpu_arch", "weights_sha256")
        missing_prov = [k for k in required_prov if not runtime.get(k)]
        if missing_prov:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-AF3-004",
                    model="af3",
                    location="$.runtime",
                    message=f"AF3 run manifest missing provenance field(s): {', '.join(missing_prov)}.",
                )
            )

    return findings


def _validate_af3_msa_and_templates(
    body: dict[str, Any],
    seq: str,
    eloc: str,
    base_dir: Path,
    no_path_check: bool,
    findings: list[Finding],
) -> None:
    for inline_key, path_key in (
        ("unpairedMsa", "unpairedMsaPath"),
        ("pairedMsa", "pairedMsaPath"),
    ):
        has_inline = body.get(inline_key) is not None
        has_path = body.get(path_key) is not None
        if has_inline and has_path:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-AF3-003",
                    model="af3",
                    location=f"{eloc}.{inline_key}/{path_key}",
                    message=f"Cannot specify both '{inline_key}' and '{path_key}' on the same chain.",
                )
            )
        if has_path:
            raw_p = body[path_key]
            if not isinstance(raw_p, str) or not raw_p.strip():
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-003",
                        model="af3",
                        location=f"{eloc}.{path_key}",
                        message=f"'{path_key}' must be a non-empty file path string.",
                    )
                )
            elif not no_path_check and not _resolve_local_path(raw_p, base_dir).exists():
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-003",
                        model="af3",
                        location=f"{eloc}.{path_key}",
                        message=f"Referenced MSA file does not exist: '{raw_p}'.",
                    )
                )

    templates = body.get("templates")
    if templates is not None:
        if not isinstance(templates, list):
            findings.append(
                make_finding(
                    rule_id="FG-PRE-AF3-003",
                    model="af3",
                    location=f"{eloc}.templates",
                    message="'templates' must be a list of template objects.",
                )
            )
            return
        for tidx, tpl in enumerate(templates):
            tloc = f"{eloc}.templates[{tidx}]"
            if not isinstance(tpl, dict):
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-003",
                        model="af3",
                        location=tloc,
                        message="Template entry must be an object.",
                    )
                )
                continue
            has_mmcif = tpl.get("mmcif") is not None
            has_mmcif_path = tpl.get("mmcifPath") is not None
            if has_mmcif == has_mmcif_path:
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-003",
                        model="af3",
                        location=tloc,
                        message="Template must specify exclusively 'mmcif' or 'mmcifPath'.",
                    )
                )
            elif has_mmcif_path:
                raw_p = tpl["mmcifPath"]
                if not isinstance(raw_p, str) or not raw_p.strip():
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-AF3-003",
                            model="af3",
                            location=f"{tloc}.mmcifPath",
                            message="Template 'mmcifPath' must be a non-empty string.",
                        )
                    )
                elif not no_path_check and not _resolve_local_path(raw_p, base_dir).exists():
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-AF3-003",
                            model="af3",
                            location=f"{tloc}.mmcifPath",
                            message=f"Referenced template mmcifPath does not exist: '{raw_p}'.",
                        )
                    )

            q_idx = tpl.get("queryIndices")
            t_idx = tpl.get("templateIndices")
            if (
                not isinstance(q_idx, list)
                or not isinstance(t_idx, list)
                or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in q_idx)
                or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in t_idx)
            ):
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-003",
                        model="af3",
                        location=tloc,
                        message="Template 'queryIndices' and 'templateIndices' must be lists of non-negative integers.",
                    )
                )
            elif len(q_idx) != len(t_idx):
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-003",
                        model="af3",
                        location=tloc,
                        message=(
                            f"Template index length mismatch: len(queryIndices)={len(q_idx)} "
                            f"!= len(templateIndices)={len(t_idx)}."
                        ),
                    )
                )
            elif seq and any(v >= len(seq) for v in q_idx):
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-AF3-003",
                        model="af3",
                        location=f"{tloc}.queryIndices",
                        message=f"Template queryIndices contains out-of-bounds index for sequence length {len(seq)}.",
                    )
                )


def _validate_boltz2_fasta(path: Path, no_path_check: bool) -> list[Finding]:
    findings: list[Finding] = []
    records = parse_fasta(path)
    base_dir = path.parent
    seen_ids: set[str] = set()
    for idx, (header, payload) in enumerate(records, start=1):
        loc = f"record[{idx}]"
        parts = [p.strip() for p in header.split("|")]
        if len(parts) < 2 or not parts[0]:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-BOLTZ-001",
                    model="boltz2",
                    location=loc,
                    message=f"Boltz-2 FASTA header '{header}' must follow '>CHAIN_ID|ENTITY_TYPE[|MSA_PATH]'.",
                )
            )
            continue
        cid = parts[0]
        etype = parts[1].lower()
        if cid in seen_ids:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-BOLTZ-001",
                    model="boltz2",
                    location=loc,
                    message=f"Duplicate chain id '{cid}' in Boltz-2 FASTA.",
                )
            )
        else:
            seen_ids.add(cid)
        if etype not in _BOLTZ_FASTA_ENTITIES:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-BOLTZ-001",
                    model="boltz2",
                    location=loc,
                    message=(
                        f"Unrecognized Boltz-2 FASTA entity type '{parts[1]}' "
                        f"(expected one of {sorted(_BOLTZ_FASTA_ENTITIES)})."
                    ),
                )
            )
            continue
        if not payload.strip():
            findings.append(
                make_finding(
                    rule_id="FG-PRE-BOLTZ-001",
                    model="boltz2",
                    location=loc,
                    message=f"Empty payload for Boltz-2 FASTA record '{header}'.",
                )
            )
        elif etype in _POLYMER_ALPHABETS:
            _validate_polymer_seq(payload, etype, loc, "FG-PRE-BOLTZ-001", "boltz2", findings)

        if len(parts) >= 3 and parts[2] and parts[2].lower() != "empty" and not no_path_check:
            msa_p = parts[2]
            if not _resolve_local_path(msa_p, base_dir).exists():
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-BOLTZ-001",
                        model="boltz2",
                        location=f"{loc}.msa",
                        message=f"Referenced Boltz-2 FASTA MSA file does not exist: '{msa_p}'.",
                    )
                )
    return findings


def _validate_boltz2(data: Any, input_path: Path, no_path_check: bool) -> list[Finding]:
    if input_path.suffix.lower() in {".fa", ".fasta", ".faa"}:
        return _validate_boltz2_fasta(input_path, no_path_check=no_path_check)

    findings: list[Finding] = []
    if not isinstance(data, dict):
        findings.append(
            make_finding(
                rule_id="FG-PRE-BOLTZ-001",
                model="boltz2",
                location="$",
                message="Boltz-2 input must be a YAML/JSON object.",
            )
        )
        return findings

    base_dir = input_path.parent
    seen_ids: set[str] = set()
    ligand_ids: set[str] = set()
    affinity_requested = False

    sequences = data.get("sequences")
    is_cli_manifest = sequences is None and any(
        k in data for k in ("cli_args", "affinity", "predict_affinity", "affinity_mw_correction")
    )

    if not is_cli_manifest:
        if not isinstance(sequences, list) or not sequences:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-BOLTZ-001",
                    model="boltz2",
                    location="$.sequences",
                    message="Boltz-2 input requires a non-empty 'sequences' list.",
                )
            )
        else:
            valid_entities = {"protein", "rna", "dna", "ligand"}
            for idx, item in enumerate(sequences):
                loc = f"$.sequences[{idx}]"
                if not isinstance(item, dict):
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-BOLTZ-001",
                            model="boltz2",
                            location=loc,
                            message="Sequence entry must be a mapping.",
                        )
                    )
                    continue
                ekeys = [k for k in item.keys() if k in valid_entities]
                if len(ekeys) != 1:
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-BOLTZ-001",
                            model="boltz2",
                            location=loc,
                            message=f"Entry must contain one entity key from {sorted(valid_entities)}.",
                        )
                    )
                    continue
                etype = ekeys[0]
                body = item[etype]
                eloc = f"{loc}.{etype}"
                if not isinstance(body, dict):
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-BOLTZ-001",
                            model="boltz2",
                            location=eloc,
                            message=f"'{etype}' value must be a mapping.",
                        )
                    )
                    continue
                ids = _check_chain_ids(
                    body.get("id"),
                    f"{eloc}.id",
                    seen_ids,
                    "FG-PRE-BOLTZ-001",
                    "boltz2",
                    findings,
                    strict_alnum=False,
                )
                if etype in _POLYMER_ALPHABETS:
                    _validate_polymer_seq(
                        body.get("sequence"),
                        etype,
                        f"{eloc}.sequence",
                        "FG-PRE-BOLTZ-001",
                        "boltz2",
                        findings,
                    )
                    msa_val = body.get("msa")
                    if msa_val is not None:
                        if not isinstance(msa_val, str) or not msa_val.strip():
                            findings.append(
                                make_finding(
                                    rule_id="FG-PRE-BOLTZ-001",
                                    model="boltz2",
                                    location=f"{eloc}.msa",
                                    message="Boltz-2 'msa' must be 'empty' or a non-empty file path string.",
                                )
                            )
                        elif msa_val.strip().lower() != "empty" and not no_path_check:
                            if not _resolve_local_path(msa_val.strip(), base_dir).exists():
                                findings.append(
                                    make_finding(
                                        rule_id="FG-PRE-BOLTZ-001",
                                        model="boltz2",
                                        location=f"{eloc}.msa",
                                        message=f"Referenced Boltz-2 MSA file does not exist: '{msa_val}'.",
                                    )
                                )
                else:
                    ligand_ids.update(ids)
                    has_smiles = body.get("smiles") is not None
                    has_ccd = body.get("ccd") is not None
                    if has_smiles == has_ccd:
                        findings.append(
                            make_finding(
                                rule_id="FG-PRE-BOLTZ-001",
                                model="boltz2",
                                location=eloc,
                                message="Boltz-2 ligand must specify exclusively 'smiles' or 'ccd'.",
                            )
                        )

        properties = data.get("properties")
        if properties is not None:
            if not isinstance(properties, list):
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-BOLTZ-001",
                        model="boltz2",
                        location="$.properties",
                        message="'properties' must be a list.",
                    )
                )
            else:
                for pidx, prop in enumerate(properties):
                    if isinstance(prop, dict) and "affinity" in prop:
                        affinity_requested = True
                        aff = prop["affinity"]
                        ploc = f"$.properties[{pidx}].affinity"
                        if not isinstance(aff, dict) or not isinstance(aff.get("binder"), str):
                            findings.append(
                                make_finding(
                                    rule_id="FG-PRE-BOLTZ-001",
                                    model="boltz2",
                                    location=ploc,
                                    message="Affinity block requires string 'binder' chain id.",
                                )
                            )
                        elif aff["binder"] not in ligand_ids:
                            findings.append(
                                make_finding(
                                    rule_id="FG-PRE-BOLTZ-001",
                                    model="boltz2",
                                    location=f"{ploc}.binder",
                                    message=(
                                        f"Affinity binder '{aff['binder']}' does not match any "
                                        f"declared ligand chain id ({sorted(ligand_ids)})."
                                    ),
                                )
                            )

    cli_tokens = _cli_args_tokens(data)
    if (
        data.get("affinity") is True
        or data.get("predict_affinity") is True
        or any("affinity" in t and "mw_correction" not in t for t in cli_tokens)
    ):
        affinity_requested = True

    if affinity_requested:
        mw_enabled = (
            data.get("affinity_mw_correction") is True
            or "--affinity_mw_correction" in cli_tokens
            or "--affinity_mw_correction=true" in [t.lower() for t in cli_tokens]
        )
        if not mw_enabled:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-BOLTZ-002",
                    model="boltz2",
                    location="$.affinity_mw_correction",
                    message=(
                        "Boltz-2 affinity prediction requested without affinity_mw_correction enabled "
                        "(CLI defaults to OFF, dropping CASP16 Pearson R from 0.65 to ~0.52)."
                    ),
                )
            )

    return findings


def _validate_chai(path: Path, data: Any) -> list[Finding]:
    findings: list[Finding] = []
    if path.suffix.lower() in {".fa", ".fasta", ".faa"}:
        records = parse_fasta(path)
        valid_entities = {"protein", "ligand", "rna", "dna"}
        for idx, (header, payload) in enumerate(records, start=1):
            loc = f"record[{idx}]"
            if not header:
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-CHAI-001",
                        model="chai",
                        location=loc,
                        message="Empty FASTA header.",
                    )
                )
                continue
            entity_type: str | None = None
            if "|" in header:
                prefix, rest = header.split("|", 1)
                entity_type = prefix.strip().lower()
                if entity_type not in valid_entities:
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-CHAI-001",
                            model="chai",
                            location=loc,
                            message=(
                                f"Unrecognized Chai FASTA entity prefix '{prefix}' "
                                f"(expected one of {sorted(valid_entities)})."
                            ),
                        )
                    )
                if not rest.strip():
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-CHAI-001",
                            model="chai",
                            location=loc,
                            message=f"Chai FASTA header '{header}' missing entity name after '|'.",
                        )
                    )
            if not payload.strip():
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-CHAI-001",
                        model="chai",
                        location=loc,
                        message=f"Empty sequence/SMILES payload for header '{header}'.",
                    )
                )
            elif entity_type in _POLYMER_ALPHABETS:
                _validate_polymer_seq(
                    payload, entity_type, loc, "FG-PRE-CHAI-001", "chai", findings
                )
        return findings

    if isinstance(data, dict):
        cli_tokens = _cli_args_tokens(data)
        has_seed = (
            data.get("seed") is not None
            or data.get("expect_deterministic") is True
            or any(t == "--seed" or t.startswith("--seed=") for t in cli_tokens)
        )
        if has_seed:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-CHAI-002",
                    model="chai",
                    location="$.seed",
                    message=(
                        "Chai manifest sets --seed / seed, but Chai-1 fp16 CUDA diffusion is "
                        "non-deterministic (~0.65 A mean per-atom RMSD across identical runs)."
                    ),
                )
            )
    return findings


def _validate_openfold3(data: Any) -> list[Finding]:
    findings: list[Finding] = []
    if not isinstance(data, dict):
        findings.append(
            make_finding(
                rule_id="FG-PRE-OF3-001",
                model="openfold3",
                location="$",
                message="OpenFold3 input must be a JSON/YAML object.",
            )
        )
        return findings

    has_rna = False
    has_ligand = False
    queries = data.get("queries")
    if not isinstance(queries, dict) or not queries:
        findings.append(
            make_finding(
                rule_id="FG-PRE-OF3-001",
                model="openfold3",
                location="$.queries",
                message="OpenFold3 input requires a non-empty 'queries' mapping.",
            )
        )
    else:
        valid_mols = {"protein", "rna", "dna", "ligand"}
        for qname, qbody in queries.items():
            qloc = f"$.queries.{qname}"
            if not isinstance(qbody, dict) or not isinstance(qbody.get("chains"), list) or not qbody["chains"]:
                findings.append(
                    make_finding(
                        rule_id="FG-PRE-OF3-001",
                        model="openfold3",
                        location=qloc,
                        message="Query must define a non-empty 'chains' list.",
                    )
                )
                continue
            seen_ids: set[str] = set()
            for cidx, chain in enumerate(qbody["chains"]):
                cloc = f"{qloc}.chains[{cidx}]"
                if not isinstance(chain, dict):
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-OF3-001",
                            model="openfold3",
                            location=cloc,
                            message="Chain entry must be an object.",
                        )
                    )
                    continue
                mtype = str(chain.get("molecule_type", "")).lower()
                if mtype not in valid_mols:
                    findings.append(
                        make_finding(
                            rule_id="FG-PRE-OF3-001",
                            model="openfold3",
                            location=f"{cloc}.molecule_type",
                            message=f"Invalid molecule_type {chain.get('molecule_type')!r} (expected {sorted(valid_mols)}).",
                        )
                    )
                    continue
                _check_chain_ids(
                    chain.get("chain_ids"),
                    f"{cloc}.chain_ids",
                    seen_ids,
                    "FG-PRE-OF3-001",
                    "openfold3",
                    findings,
                    strict_alnum=False,
                )
                if mtype in _POLYMER_ALPHABETS:
                    if mtype == "rna":
                        has_rna = True
                    _validate_polymer_seq(
                        chain.get("sequence"),
                        mtype,
                        f"{cloc}.sequence",
                        "FG-PRE-OF3-001",
                        "openfold3",
                        findings,
                    )
                else:
                    has_ligand = True
                    has_smiles = bool(chain.get("smiles"))
                    has_ccd = bool(chain.get("ccd_codes"))
                    if not (has_smiles or has_ccd):
                        findings.append(
                            make_finding(
                                rule_id="FG-PRE-OF3-001",
                                model="openfold3",
                                location=cloc,
                                message="OpenFold3 ligand chain requires 'smiles' or 'ccd_codes'.",
                            )
                        )

    # FG-PRE-OF3-002: preview2 ROCm/rocBLASLt RNA & ligand confidence-ranking caveats
    version_str = str(data.get("model_version", data.get("version", ""))).lower()
    backend_str = str(data.get("backend", data.get("hardware", data.get("gpu_backend", "")))).lower()
    is_preview2 = "preview2" in version_str or "of3p2" in version_str or not version_str

    if is_preview2 and has_rna and any(tok in backend_str for tok in ("rocm", "amd", "rocblaslt")):
        findings.append(
            make_finding(
                rule_id="FG-PRE-OF3-002",
                model="openfold3",
                location="$.backend",
                message=(
                    "OpenFold3-preview2 RNA inference on AMD ROCm/rocBLASLt has documented "
                    "RNA chemical validity bugs."
                ),
            )
        )

    num_samples = data.get("num_diffusion_samples", data.get("num_samples"))
    conf_only = data.get("selection_strategy") == "confidence_only" or data.get(
        "use_confidence_ranking_only"
    ) is True
    if is_preview2 and has_ligand and (conf_only or (isinstance(num_samples, int) and num_samples <= 1)):
        findings.append(
            make_finding(
                rule_id="FG-PRE-OF3-002",
                model="openfold3",
                location="$.num_diffusion_samples",
                message=(
                    "OpenFold3-preview2 ligand run uses single-sample or confidence-only top-1 ranking "
                    "(preview2 confidence ranking fails to reliably select top ligand poses)."
                ),
            )
        )

    return findings


def _validate_bindcraft(data: Any) -> list[Finding]:
    findings: list[Finding] = []
    if not isinstance(data, dict):
        return findings
    has_seed = data.get("seed") is not None or data.get("expect_deterministic") is True
    if has_seed:
        findings.append(
            make_finding(
                rule_id="FG-PRE-BINDCRAFT-001",
                model="bindcraft",
                location="$.seed",
                message=(
                    "BindCraft manifest specifies a saved seed for replay, but ColabDesign "
                    "sequence-mutation utilities do not honor fixed seeds across trajectories."
                ),
            )
        )
    return findings


def _validate_ligandmpnn(data: Any) -> list[Finding]:
    findings: list[Finding] = []
    if not isinstance(data, dict):
        return findings

    cli_tokens = _cli_args_tokens(data)
    cli_lower = [t.lower() for t in cli_tokens]

    # Resolve model type from structured fields or CLI flags
    model_val = str(data.get("model_type") or data.get("model") or "").strip().lower()
    if not model_val:
        for i, tok in enumerate(cli_lower):
            if tok in {"--model", "--model_type"} and i + 1 < len(cli_lower):
                model_val = cli_lower[i + 1].strip("\"'")
            elif tok.startswith("--model=") or tok.startswith("--model_type="):
                model_val = tok.split("=", 1)[1].strip("\"'")

    protein_mpnn_aliases = {"proteinmpnn", "protein_mpnn", "original_proteinmpnn"}

    bias_keys = (
        "bias_AA_per_residue",
        "bias-AA-per-residue",
        "bias_by_res_jsonl",
        "bias_aa_per_residue",
    )
    has_bias_field = any(bool(data.get(k)) for k in bias_keys)
    has_bias_cli = any(
        t.startswith("--bias-aa-per-residue")
        or t.startswith("--bias_aa_per_residue")
        or t.startswith("--bias_by_res_jsonl")
        or t.startswith("--bias-by-res-jsonl")
        for t in cli_lower
    )

    if model_val in protein_mpnn_aliases and (has_bias_field or has_bias_cli):
        findings.append(
            make_finding(
                rule_id="FG-PRE-MPNN-001",
                model="ligandmpnn",
                location="$.bias_AA_per_residue",
                message=(
                    f"Per-residue amino-acid bias flag is silently ignored when running with "
                    f"model_type='{model_val}' (LigandMPNN#59)."
                ),
            )
        )
    return findings


def _validate_evo2(data: Any) -> list[Finding]:
    findings: list[Finding] = []
    if not isinstance(data, dict):
        return findings

    model_name = str(data.get("model_name", data.get("checkpoint", ""))).lower()
    expected = data.get("expected_num_layers", data.get("model_card_layers"))
    actual = data.get("actual_num_layers", data.get("num_layers"))
    if actual is None and isinstance(data.get("layers"), list):
        actual = len(data["layers"])

    if isinstance(expected, int) and isinstance(actual, int) and actual != expected:
        findings.append(
            make_finding(
                rule_id="FG-PRE-EVO2-001",
                model="evo2",
                location="$.actual_num_layers",
                message=(
                    f"Checkpoint layer-count mismatch: actual_num_layers={actual} "
                    f"!= expected_num_layers={expected} (model card parity failure)."
                ),
            )
        )
    elif "evo2_20b" in model_name or "evo2-20b" in model_name:
        if not isinstance(actual, int) or actual < 50:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-EVO2-001",
                    model="evo2",
                    location="$.actual_num_layers",
                    message=(
                        f"evo2_20b manifest reports actual_num_layers={actual!r} "
                        "(known pruned 24-layer release issue; expected 50 layers per model card)."
                    ),
                )
            )
        elif data.get("sanity_passed") is False:
            findings.append(
                make_finding(
                    rule_id="FG-PRE-EVO2-001",
                    model="evo2",
                    location="$.sanity_passed",
                    message="evo2_20b checkpoint manifest reports failed official sanity check.",
                )
            )

    return findings


def run_preflight(
    input_path: Path,
    model: str = "auto",
    no_path_check: bool = False,
    strict: bool = False,
) -> Report:
    """Run deterministic preflight validation against an input file or run manifest."""
    if model not in SUPPORTED_MODELS:
        raise FoldGuardUsageError(
            f"Unsupported --model '{model}'. Choose from: {', '.join(SUPPORTED_MODELS)}."
        )

    suffix = input_path.suffix.lower()
    data: Any = None
    if suffix in {".json", ".yaml", ".yml"}:
        data = load_structured(input_path)
    elif suffix in {".fa", ".fasta", ".faa"}:
        data = None
    else:
        raise FoldGuardUsageError(
            f"Unsupported preflight input extension '{suffix}' for '{input_path}'. "
            "Supported: .json, .yaml, .yml, .fa, .fasta, .faa."
        )

    resolved_model = detect_model(input_path, data) if model == "auto" else model

    if resolved_model == "af3":
        findings = _validate_af3(data, input_path, no_path_check=no_path_check)
    elif resolved_model == "boltz2":
        findings = _validate_boltz2(data, input_path, no_path_check=no_path_check)
    elif resolved_model == "chai":
        findings = _validate_chai(input_path, data)
    elif resolved_model == "openfold3":
        findings = _validate_openfold3(data)
    elif resolved_model == "bindcraft":
        findings = _validate_bindcraft(data)
    elif resolved_model == "ligandmpnn":
        findings = _validate_ligandmpnn(data)
    elif resolved_model == "evo2":
        findings = _validate_evo2(data)
    else:
        raise FoldGuardUsageError(f"Unsupported model '{resolved_model}'.")

    report = Report(
        command="preflight",
        target=str(input_path),
        detected_mode=resolved_model,
        findings=findings,
    )
    return report.finalize(strict=strict)
