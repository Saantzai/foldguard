"""Core data structures and 1-to-1 GAP-001 evidence rule registry for FoldGuard."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """Finding severity levels ordered from informational to blocking error."""

    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


class FoldGuardUsageError(Exception):
    """Raised on missing files, malformed inputs, or invalid CLI invocations (exit code 2)."""


@dataclass(frozen=True)
class RuleSpec:
    """Metadata linking a FoldGuard rule ID directly to a GAP-001 evidence source."""

    rule_id: str
    models: str
    category: str  # "hard_error" | "advisory_warning"
    verified_against: str
    evidence_url: str
    default_severity: Severity
    fix_hint: str


RULE_REGISTRY: dict[str, RuleSpec] = {
    # =========================================================================
    # HARD ERRORS - Verified Deterministic Schema, Flag & Numerical Checks
    # =========================================================================
    "FG-PRE-AF3-001": RuleSpec(
        rule_id="FG-PRE-AF3-001",
        models="AlphaFold 3",
        category="hard_error",
        verified_against="google-deepmind/alphafold3 @ b66c7137b5f9 (schema v1-v4)",
        evidence_url="https://github.com/google-deepmind/alphafold3/issues/732",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Provide a valid AF3 JSON header with dialect='alphafold3', positive integer "
            "version, non-empty unique integer modelSeeds, and a non-empty sequences list."
        ),
    ),
    "FG-PRE-AF3-002": RuleSpec(
        rule_id="FG-PRE-AF3-002",
        models="AlphaFold 3",
        category="hard_error",
        verified_against="google-deepmind/alphafold3 @ b66c7137b5f9 (docs/input.md)",
        evidence_url="https://github.com/google-deepmind/alphafold3/issues/732",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Fix duplicate/invalid chain IDs, illegal sequence characters, missing/conflicting "
            "smiles vs ccdCodes, or mutually exclusive/malformed userCCD vs userCCDPath."
        ),
    ),
    "FG-PRE-AF3-003": RuleSpec(
        rule_id="FG-PRE-AF3-003",
        models="AlphaFold 3",
        category="hard_error",
        verified_against="google-deepmind/alphafold3 @ b66c7137b5f9 (docs/input.md)",
        evidence_url="https://github.com/google-deepmind/alphafold3/issues/732",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Remove conflicting inline vs *Path MSA fields, verify referenced local MSA/mmCIF "
            "paths exist, and align template queryIndices/templateIndices lengths and bounds."
        ),
    ),
    "FG-PRE-BOLTZ-001": RuleSpec(
        rule_id="FG-PRE-BOLTZ-001",
        models="Boltz-2",
        category="hard_error",
        verified_against="jwohlwend/boltz @ b1ebfc46ecf5 (examples/*.yaml & *.fasta)",
        evidence_url="https://github.com/jwohlwend/boltz/issues/636",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Ensure every Boltz-2 entity has a unique chain id, valid sequence/ligand/MSA path "
            "(or msa: empty), and that properties[].affinity.binder references an existing ligand id."
        ),
    ),
    "FG-PRE-CHAI-001": RuleSpec(
        rule_id="FG-PRE-CHAI-001",
        models="Chai-1 / Chai-2",
        category="hard_error",
        verified_against="chaidiscovery/chai-lab 0.6.1 (chai-lab#426)",
        evidence_url="https://github.com/chaidiscovery/chai-lab/issues/426",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Format Chai FASTA headers as >protein|name=<id> / >ligand|name=<id> "
            "with non-empty valid payloads."
        ),
    ),
    "FG-PRE-OF3-001": RuleSpec(
        rule_id="FG-PRE-OF3-001",
        models="OpenFold3",
        category="hard_error",
        verified_against="OpenFold3-preview2 technical report",
        evidence_url="https://portal.openfold.io/reports/of3p2_technical_report.pdf",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Provide well-formed OpenFold3 queries with valid molecule_type, unique chain_ids, "
            "and required sequence or ligand definitions."
        ),
    ),
    "FG-PRE-MPNN-001": RuleSpec(
        rule_id="FG-PRE-MPNN-001",
        models="LigandMPNN / ProteinMPNN",
        category="hard_error",
        verified_against="dauparas/LigandMPNN issue #59",
        evidence_url="https://github.com/dauparas/LigandMPNN/issues/59",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Switch to --model_type ligand_mpnn (or a patched build that respects per-residue biases) "
            "or remove the per-residue bias flag (bias is not respected under ProteinMPNN weights)."
        ),
    ),
    "FG-PRE-EVO2-001": RuleSpec(
        rule_id="FG-PRE-EVO2-001",
        models="Evo2 (evo2_20b)",
        category="hard_error",
        verified_against="ArcInstitute/evo2 issue #238 (opened 2026-11-24)",
        evidence_url="https://github.com/ArcInstitute/evo2/issues/238",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Verify checkpoint layer count matches the 50-layer model card and run official sanity "
            "loss/accuracy checks (comparing results with foldguard diff) before downstream use."
        ),
    ),
    "FG-DIFF-COORD-001": RuleSpec(
        rule_id="FG-DIFF-COORD-001",
        models="AlphaFold 3, Chai-1/2 (general PDB/mmCIF)",
        category="hard_error",
        verified_against="AF3 v3.0.4 (#772, opened 2026-10-23), chai-lab (#426), RCSB 2PTN/1EJG/1B3A",
        evidence_url="https://github.com/google-deepmind/alphafold3/issues/772 ; https://github.com/chaidiscovery/chai-lab/issues/426",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Investigate XLA compilation cache drift (AF3) or Chai same-seed inference nondeterminism; "
            "confirm matched residue overlap or widen --tol explicitly if stochastic spread is accepted."
        ),
    ),
    "FG-DIFF-META-001": RuleSpec(
        rule_id="FG-DIFF-META-001",
        models="AlphaFold 3 (general run metadata)",
        category="hard_error",
        verified_against="AF3 v3.0.1 vs v3.0.4 (#743; #772 opened 2026-10-23)",
        evidence_url="https://github.com/google-deepmind/alphafold3/issues/743 ; https://github.com/google-deepmind/alphafold3/issues/772",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Re-validate downstream score thresholds whenever model_version changes even on "
            "byte-identical weights, and pin XLA/runtime metadata across comparable runs."
        ),
    ),
    "FG-DIFF-PAE-001": RuleSpec(
        rule_id="FG-DIFF-PAE-001",
        models="AlphaFold 3",
        category="hard_error",
        verified_against="AF3 v3.0.1 vs v3.0.4 (#743)",
        evidence_url="https://github.com/google-deepmind/alphafold3/issues/743",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Audit AF3 version upgrade (e.g., 3.0.1 -> 3.0.4) before reusing fixed PAE filtering "
            "cutoffs; recalibrate decision thresholds on a reference validation set."
        ),
    ),
    "FG-DIFF-RANK-001": RuleSpec(
        rule_id="FG-DIFF-RANK-001",
        models="Boltz-2, OpenFold3",
        category="hard_error",
        verified_against="jwohlwend/boltz @ b1ebfc46ecf5 (#636), OpenFold3-preview2",
        evidence_url="https://github.com/jwohlwend/boltz/issues/636 ; https://portal.openfold.io/reports/of3p2_technical_report.pdf",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Audit flags, checkpoints, and environment versions between runs before comparing "
            "Boltz-2 affinity or OpenFold3 confidence rankings."
        ),
    ),
    "FG-DIFF-EMB-001": RuleSpec(
        rule_id="FG-DIFF-EMB-001",
        models="Profluent E1",
        category="hard_error",
        verified_against="Profluent-AI/E1 issue #7",
        evidence_url="https://github.com/Profluent-AI/E1/issues/7",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Observed E1 token embeddings can diverge between sequential loops and single-sequence runs "
            "(Profluent-AI/E1#7); verify against clean single-sequence invocations before downstream use."
        ),
    ),
    "FG-DIFF-SEQ-001": RuleSpec(
        rule_id="FG-DIFF-SEQ-001",
        models="BindCraft",
        category="hard_error",
        verified_against="martinpacesa/BindCraft issue #351",
        evidence_url="https://github.com/martinpacesa/BindCraft/issues/351",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Saved BindCraft seeds do not guarantee identical replay (unseeded ColabDesign mutations: "
            "reporter's hypothesis, maintainer concurs, unconfirmed; BindCraft#351); treat replicates as stochastic ensembles."
        ),
    ),
    "FG-DIFF-SANITY-001": RuleSpec(
        rule_id="FG-DIFF-SANITY-001",
        models="Evo2 (evo2_20b)",
        category="hard_error",
        verified_against="ArcInstitute/evo2 issue #238 (opened 2026-11-24)",
        evidence_url="https://github.com/ArcInstitute/evo2/issues/238",
        default_severity=Severity.ERROR,
        fix_hint=(
            "Quarantine the checkpoint before production runs; confirm unpruned weights and reproduce "
            "official sanity loss/accuracy targets (e.g., loss 0.2167 / acc 91.67% expected in test_evo2.py)."
        ),
    ),
    # =========================================================================
    # ADVISORY WARNINGS - Documented Runtime, Non-Determinism & Symmetry Caveats
    # =========================================================================
    "FG-PRE-AF3-004": RuleSpec(
        rule_id="FG-PRE-AF3-004",
        models="AlphaFold 3",
        category="advisory_warning",
        verified_against="AF3 v3.0.4 (issue #772, opened 2026-10-23)",
        evidence_url="https://github.com/google-deepmind/alphafold3/issues/772",
        default_severity=Severity.WARN,
        fix_hint=(
            "Pin a persistent XLA/JAX compilation cache directory and record af3_version, "
            "jax_version, gpu_arch, and weights_sha256 in the run manifest; verify outputs with foldguard diff."
        ),
    ),
    "FG-PRE-BOLTZ-002": RuleSpec(
        rule_id="FG-PRE-BOLTZ-002",
        models="Boltz-2",
        category="advisory_warning",
        verified_against="jwohlwend/boltz @ b1ebfc46ecf5 (issue #636)",
        evidence_url="https://github.com/jwohlwend/boltz/issues/636",
        default_severity=Severity.WARN,
        fix_hint=(
            "Benchmark Boltz-2 affinity outputs on your own held-out set, log exact flags/checkpoints, "
            "and track cross-run score drift with foldguard diff."
        ),
    ),
    "FG-PRE-CHAI-002": RuleSpec(
        rule_id="FG-PRE-CHAI-002",
        models="Chai-1 / Chai-2",
        category="advisory_warning",
        verified_against="chaidiscovery/chai-lab 0.6.1 (issue #426)",
        evidence_url="https://github.com/chaidiscovery/chai-lab/issues/426",
        default_severity=Severity.WARN,
        fix_hint=(
            "Treat Chai --seed as non-deterministic (~0.65 A RMSD spread across same-config repeats); "
            "log run coordinates and verify cross-run spread with foldguard diff."
        ),
    ),
    "FG-PRE-OF3-002": RuleSpec(
        rule_id="FG-PRE-OF3-002",
        models="OpenFold3 (preview2)",
        category="advisory_warning",
        verified_against="OpenFold3-preview2 technical report",
        evidence_url="https://portal.openfold.io/reports/of3p2_technical_report.pdf",
        default_severity=Severity.WARN,
        fix_hint=(
            "Avoid unverified rocBLASLt RNA runs on preview2, and do not rely solely on confidence-only "
            "top-1 ligand pose ranking; audit pose-vs-confidence ranking with foldguard diff."
        ),
    ),
    "FG-PRE-BINDCRAFT-001": RuleSpec(
        rule_id="FG-PRE-BINDCRAFT-001",
        models="BindCraft",
        category="advisory_warning",
        verified_against="martinpacesa/BindCraft issue #351",
        evidence_url="https://github.com/martinpacesa/BindCraft/issues/351",
        default_severity=Severity.WARN,
        fix_hint=(
            "Do not assume exact trajectory replay from saved BindCraft seed alone (unseeded ColabDesign "
            "mutations: reporter's hypothesis, maintainer concurs, unconfirmed; BindCraft#351); archive sequences and compare with foldguard diff."
        ),
    ),
    "FG-DIFF-COORD-002": RuleSpec(
        rule_id="FG-DIFF-COORD-002",
        models="Homomer / Symmetric Multimer PDB/mmCIF",
        category="advisory_warning",
        verified_against="RCSB 1B3A homodimer (general structural biology symmetry limit)",
        evidence_url="https://github.com/google-deepmind/alphafold3/issues/772",
        default_severity=Severity.WARN,
        fix_hint=(
            "Identical-sequence homomer chains detected; naive chain-ID-matched Kabsch RMSD "
            "may overestimate drift if symmetric chains swapped labels (use US-align or OpenStructure for symmetry-aware RMSD)."
        ),
    ),
    "FG-DIFF-RANK-002": RuleSpec(
        rule_id="FG-DIFF-RANK-002",
        models="OpenFold3 (preview2)",
        category="advisory_warning",
        verified_against="OpenFold3-preview2 technical report",
        evidence_url="https://portal.openfold.io/reports/of3p2_technical_report.pdf",
        default_severity=Severity.WARN,
        fix_hint=(
            "Do not rely solely on single top-1 confidence ranking for ligand pose selection; "
            "inspect top-N poses or rescore with an independent metric."
        ),
    ),
}


@dataclass(frozen=True)
class Finding:
    """Single deterministic validation or regression finding."""

    rule_id: str
    severity: Severity
    model: str
    location: str
    message: str
    evidence_url: str
    fix_hint: str

    def to_dict(self) -> dict[str, str]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "model": self.model,
            "location": self.location,
            "message": self.message,
            "evidence_url": self.evidence_url,
            "fix_hint": self.fix_hint,
        }


def make_finding(
    rule_id: str,
    model: str,
    location: str,
    message: str,
    severity: Severity | None = None,
    fix_hint: str | None = None,
) -> Finding:
    """Create a Finding backed by the canonical RULE_REGISTRY entry."""
    spec = RULE_REGISTRY[rule_id]
    return Finding(
        rule_id=rule_id,
        severity=severity or spec.default_severity,
        model=model,
        location=location,
        message=message,
        evidence_url=spec.evidence_url,
        fix_hint=fix_hint or spec.fix_hint,
    )


@dataclass(frozen=True)
class DiffMetric:
    """Single quantitative or metadata comparison metric emitted by `foldguard diff`."""

    name: str
    value_a: float | int | str | None
    value_b: float | int | str | None
    delta: float | int | str | None
    threshold: float | int | str | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value_a": self.value_a,
            "value_b": self.value_b,
            "delta": self.delta,
            "threshold": self.threshold,
            "passed": self.passed,
        }


@dataclass
class Report:
    """Unified report produced by both `foldguard preflight` and `foldguard diff`."""

    command: str
    target: str
    detected_mode: str
    status: str = "PASS"
    findings: list[Finding] = field(default_factory=list)
    metrics: list[DiffMetric] = field(default_factory=list)
    summary: dict[str, int] = field(default_factory=dict)

    def finalize(self, strict: bool = False) -> Report:
        errors = sum(1 for f in self.findings if f.severity == Severity.ERROR)
        warnings = sum(1 for f in self.findings if f.severity == Severity.WARN)
        info = sum(1 for f in self.findings if f.severity == Severity.INFO)
        self.summary = {"errors": errors, "warnings": warnings, "info": info}
        if errors > 0 or (strict and warnings > 0):
            self.status = "FAIL"
        elif warnings > 0:
            self.status = "WARN"
        else:
            self.status = "PASS"
        return self

    def exit_code(self, strict: bool = False) -> int:
        self.finalize(strict=strict)
        return 1 if self.status == "FAIL" else 0

    def to_dict(self) -> dict[str, Any]:
        self.finalize()
        return {
            "command": self.command,
            "target": self.target,
            "detected_mode": self.detected_mode,
            "status": self.status,
            "summary": dict(self.summary),
            "metrics": [m.to_dict() for m in self.metrics],
            "findings": [f.to_dict() for f in self.findings],
        }
