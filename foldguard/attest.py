"""Sigstore keyless CI attestation and bundle verification (`foldguard attest`, `foldguard verify-bundle`).

Layers 1 & 2 trust module:
  - Layer 1: Keyless Sigstore signing bound to an exact GitHub Actions workflow OIDC identity.
  - Layer 2: Immutable Rekor transparency-log timestamp included in the Sigstore bundle.

This module requires the optional ``sigstore`` dependency (``pip install "foldguard[attest]"``).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foldguard.campaign import load_and_validate_campaign
from foldguard.models import FoldGuardUsageError
from foldguard.verify import EXIT_INCOMPLETE, EXIT_MISMATCH, verify_receipt

DEFAULT_GITHUB_OIDC_ISSUER = "https://token.actions.githubusercontent.com"

CI_ONLY_ERROR = (
    "attest runs only in CI. Keyless signing from a personal machine publishes "
    "the signer's email permanently in the public Rekor log."
)
MISSING_EXTRA_HINT = 'Optional dependency "sigstore" is not installed. Install it with: pip install "foldguard[attest]"'


@dataclass(frozen=True)
class SigstoreRuntime:
    """Lazy-imported Sigstore 4.x public API bindings (mockable in offline tests)."""

    Bundle: Any
    ClientTrustConfig: Any
    IdentityToken: Any
    SigningContext: Any
    Verifier: Any
    Identity: Any
    VerificationError: type[Exception]
    detect_credential: Any


def _load_sigstore() -> SigstoreRuntime:
    """Import sigstore lazily; raise FoldGuardUsageError (exit 2) if extra is not installed."""
    try:
        from sigstore.errors import VerificationError
        from sigstore.models import Bundle, ClientTrustConfig
        from sigstore.oidc import IdentityToken, detect_credential
        from sigstore.sign import SigningContext
        from sigstore.verify import Verifier
        from sigstore.verify.policy import Identity
    except ImportError as exc:
        raise FoldGuardUsageError(MISSING_EXTRA_HINT) from exc

    return SigstoreRuntime(
        Bundle=Bundle,
        ClientTrustConfig=ClientTrustConfig,
        IdentityToken=IdentityToken,
        SigningContext=SigningContext,
        Verifier=Verifier,
        Identity=Identity,
        VerificationError=VerificationError,
        detect_credential=detect_credential,
    )


def _is_github_actions() -> bool:
    return os.environ.get("GITHUB_ACTIONS", "").strip().lower() == "true"


@dataclass
class AttestResult:
    """Structured outcome of `foldguard attest`."""

    file_path: str
    bundle_path: str
    file_sha256: str
    size_bytes: int
    identity: str | None = None


def run_attest(file_path: Path, bundle_path: Path) -> AttestResult:
    """Sign the exact raw bytes of a file using ambient GitHub Actions OIDC and write a Sigstore bundle."""
    if not _is_github_actions():
        raise FoldGuardUsageError(CI_ONLY_ERROR)

    ss = _load_sigstore()

    if not file_path.exists() or not file_path.is_file():
        raise FoldGuardUsageError(f"File not found: {file_path}")

    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise FoldGuardUsageError(f"Failed to read file '{file_path}': {exc}") from exc

    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    raw_token = ss.detect_credential()
    if not raw_token:
        raise FoldGuardUsageError(
            "No ambient GitHub Actions OIDC token found. "
            "Ensure the workflow job grants 'permissions: id-token: write'."
        )

    try:
        identity_token = ss.IdentityToken(raw_token)
        trust_config = ss.ClientTrustConfig.production()
        ctx = ss.SigningContext.from_trust_config(trust_config)
        with ctx.signer(identity_token, cache=True) as signer:
            bundle = signer.sign_artifact(raw_bytes)
        bundle_json = bundle.to_json()
    except Exception as exc:
        raise FoldGuardUsageError(f"Sigstore signing failed: {exc}") from exc

    if not bundle_json.endswith("\n"):
        bundle_json += "\n"

    try:
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        bundle_path.write_bytes(bundle_json.encode("utf-8"))
    except OSError as exc:
        raise FoldGuardUsageError(f"Failed to write bundle '{bundle_path}': {exc}") from exc

    identity_str = getattr(identity_token, "identity", None)
    return AttestResult(
        file_path=str(file_path),
        bundle_path=str(bundle_path),
        file_sha256=file_sha256,
        size_bytes=len(raw_bytes),
        identity=str(identity_str) if identity_str else None,
    )


def render_attest_result(result: AttestResult) -> str:
    """Render pure-ASCII summary after CI attestation."""
    lines = [
        f"ATTESTED | File: {result.file_path} | Bundle: {result.bundle_path}",
        f"  sha256     : {result.file_sha256} ({result.size_bytes} bytes)",
    ]
    if result.identity:
        lines.append(f"  identity   : {result.identity}")
    return "\n".join(lines)


@dataclass
class BundleVerifyResult:
    """Structured outcome of `foldguard verify-bundle`."""

    exit_code: int
    status: str
    file_path: str
    bundle_path: str
    cert_identity: str
    cert_oidc_issuer: str
    details: list[str] = field(default_factory=list)


def _extract_rekor_summary(bundle_bytes: bytes) -> str | None:
    """Best-effort extract Rekor log index / integratedTime from a Sigstore bundle JSON."""
    try:
        obj = json.loads(bundle_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict):
        return None
    vm = obj.get("verificationMaterial")
    if not isinstance(vm, dict):
        return None
    entries = vm.get("tlogEntries")
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], dict):
        return None
    entry = entries[0]
    parts: list[str] = []
    if "logIndex" in entry:
        parts.append(f"logIndex={entry['logIndex']}")
    if "integratedTime" in entry:
        parts.append(f"integratedTime={entry['integratedTime']}")
    return ", ".join(parts) if parts else None


def verify_bundle(
    file_path: Path,
    bundle_path: Path,
    cert_identity: str,
    cert_oidc_issuer: str = DEFAULT_GITHUB_OIDC_ISSUER,
) -> BundleVerifyResult:
    """Verify internal FoldGuard hash integrity (receipt/campaign) and Sigstore bundle signature.

    - Missing optional sigstore extra raises FoldGuardUsageError (exit 2).
    - Exact cert_identity and cert_oidc_issuer matching only (no regex).
    - Any verification failure returns exit code 1.
    """
    ss = _load_sigstore()

    fpath_str = str(file_path)
    bpath_str = str(bundle_path)

    def _fail(reasons: list[str]) -> BundleVerifyResult:
        return BundleVerifyResult(
            exit_code=1,
            status="BUNDLE_VERIFICATION_FAILED",
            file_path=fpath_str,
            bundle_path=bpath_str,
            cert_identity=cert_identity,
            cert_oidc_issuer=cert_oidc_issuer,
            details=reasons,
        )

    if not cert_identity or not cert_identity.strip():
        return _fail(["--cert-identity must be a non-empty exact identity string"])
    if not cert_oidc_issuer or not cert_oidc_issuer.strip():
        return _fail(["--cert-oidc-issuer must be a non-empty OIDC issuer URL"])

    if not file_path.exists() or not file_path.is_file():
        return _fail([f"target file not found: {file_path}"])
    if not bundle_path.exists() or not bundle_path.is_file():
        return _fail([f"bundle file not found: {bundle_path}"])

    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        return _fail([f"failed to read target file '{file_path}': {exc}"])

    try:
        bundle_bytes = bundle_path.read_bytes()
    except OSError as exc:
        return _fail([f"failed to read bundle file '{bundle_path}': {exc}"])

    details: list[str] = []
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # Step 1: If target is a FoldGuard receipt or campaign.json, check internal hash integrity first.
    parsed_json: Any = None
    try:
        parsed_json = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        parsed_json = None

    if isinstance(parsed_json, dict) and "receipt_version" in parsed_json:
        v_res = verify_receipt(file_path)
        if v_res.exit_code in (EXIT_MISMATCH, EXIT_INCOMPLETE):
            return _fail(
                [f"receipt integrity pre-check failed ({v_res.status}): " + "; ".join(v_res.details)]
            )
        details.append(f"receipt_hash pre-check intact: {v_res.receipt_hash}")
    elif isinstance(parsed_json, dict) and "campaign_version" in parsed_json:
        camp_obj, c_errs = load_and_validate_campaign(file_path)
        if camp_obj is None:
            return _fail(["campaign integrity pre-check failed: " + "; ".join(c_errs)])
        details.append(f"campaign_id pre-check intact: {camp_obj['campaign_id']}")

    # Step 2: Verify the Sigstore bundle signature, certificate chain, exact identity, and Rekor entry.
    try:
        bundle = ss.Bundle.from_json(bundle_bytes)
        policy = ss.Identity(identity=cert_identity, issuer=cert_oidc_issuer)
        verifier = ss.Verifier.production()
        verifier.verify_artifact(raw_bytes, bundle, policy)
    except ss.VerificationError as exc:
        return _fail([f"sigstore verification failed: {exc}"])
    except Exception as exc:
        return _fail([f"sigstore bundle error: {exc}"])

    details.append(f"artifact sha256: {file_sha256} ({len(raw_bytes)} bytes)")
    details.append(f"exact identity verified: {cert_identity}")
    details.append(f"oidc issuer verified: {cert_oidc_issuer}")
    rekor_info = _extract_rekor_summary(bundle_bytes)
    if rekor_info:
        details.append(f"rekor transparency log: {rekor_info}")

    return BundleVerifyResult(
        exit_code=0,
        status="BUNDLE_VERIFIED",
        file_path=fpath_str,
        bundle_path=bpath_str,
        cert_identity=cert_identity,
        cert_oidc_issuer=cert_oidc_issuer,
        details=details,
    )


def render_bundle_verify(result: BundleVerifyResult) -> str:
    """Render pure-ASCII output for `foldguard verify-bundle`."""
    lines = [
        f"{result.status} | file={result.file_path} | bundle={result.bundle_path}"
    ]
    for item in result.details:
        lines.append(f"  - {item}")
    return "\n".join(lines)
