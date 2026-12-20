"""Offline unit tests for Layers 1+2 Sigstore keyless attestation (`attest` and `verify-bundle`).

All tests run without network access and without the optional `sigstore` package installed.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from foldguard import attest as attest_mod
from foldguard.cli import build_parser, main
from foldguard.models import FoldGuardUsageError
from foldguard.seal import compute_receipt_hash, format_receipt_pretty, sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL = REPO_ROOT / "examples" / "real"
FIXED_TS = "2026-12-20T00:00:00Z"

TAG_IDENTITY = "https://github.com/Saantzai/foldguard/.github/workflows/attest.yml@refs/tags/v0.3.0"
MAIN_IDENTITY = "https://github.com/Saantzai/foldguard/.github/workflows/attest.yml@refs/heads/main"
FORK_IDENTITY = "https://github.com/untrusted-fork/foldguard/.github/workflows/attest.yml@refs/tags/v0.3.0"
GITHUB_ISSUER = "https://token.actions.githubusercontent.com"


class _FakeVerificationError(Exception):
    pass


class _FakeBundle:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def to_json(self) -> str:
        return json.dumps(self.payload, sort_keys=True)

    @classmethod
    def from_json(cls, raw: bytes | str) -> _FakeBundle:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        obj = json.loads(text)
        if not isinstance(obj, dict) or "artifact_sha256" not in obj:
            raise ValueError("malformed fake bundle")
        return cls(obj)


class _FakeIdentityPolicy:
    def __init__(self, *, identity: str, issuer: str | None = None) -> None:
        self.identity = identity
        self.issuer = issuer


class _FakeIdentityToken:
    def __init__(self, raw_token: str) -> None:
        self.raw_token = raw_token
        self.identity = TAG_IDENTITY


def _make_fake_sigstore(
    *,
    signed_identity: str = TAG_IDENTITY,
    signed_issuer: str = GITHUB_ISSUER,
    ambient_token: str | None = "fake-oidc-jwt",
) -> attest_mod.SigstoreRuntime:
    class _FakeSigner:
        def sign_artifact(self, raw_bytes: bytes) -> _FakeBundle:
            return _FakeBundle(
                {
                    "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
                    "artifact_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "identity": signed_identity,
                    "issuer": signed_issuer,
                    "verificationMaterial": {
                        "tlogEntries": [
                            {"logIndex": "123456789", "integratedTime": "1797724800"}
                        ]
                    },
                }
            )

    class _FakeSigningContext:
        @classmethod
        def from_trust_config(cls, _cfg: Any) -> _FakeSigningContext:
            return cls()

        @contextmanager
        def signer(self, _token: Any, cache: bool = True):
            yield _FakeSigner()

    class _FakeClientTrustConfig:
        @classmethod
        def production(cls, offline: bool = False) -> _FakeClientTrustConfig:
            return cls()

    class _FakeVerifier:
        @classmethod
        def production(cls, offline: bool = False) -> _FakeVerifier:
            return cls()

        def verify_artifact(
            self,
            input_: bytes,
            bundle: _FakeBundle,
            policy: _FakeIdentityPolicy,
        ) -> None:
            actual_sha = hashlib.sha256(input_).hexdigest()
            if actual_sha != bundle.payload["artifact_sha256"]:
                raise _FakeVerificationError("artifact digest does not match bundle signature")
            if policy.identity != bundle.payload["identity"]:
                raise _FakeVerificationError(
                    f"identity mismatch: expected {policy.identity}, got {bundle.payload['identity']}"
                )
            if policy.issuer != bundle.payload["issuer"]:
                raise _FakeVerificationError(
                    f"issuer mismatch: expected {policy.issuer}, got {bundle.payload['issuer']}"
                )

    return attest_mod.SigstoreRuntime(
        Bundle=_FakeBundle,
        ClientTrustConfig=_FakeClientTrustConfig,
        IdentityToken=_FakeIdentityToken,
        SigningContext=_FakeSigningContext,
        Verifier=_FakeVerifier,
        Identity=_FakeIdentityPolicy,
        VerificationError=_FakeVerificationError,
        detect_credential=lambda: ambient_token,
    )


def test_missing_sigstore_extra_exits_2_with_exact_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _raise_missing() -> attest_mod.SigstoreRuntime:
        raise FoldGuardUsageError(attest_mod.MISSING_EXTRA_HINT)

    monkeypatch.setattr(attest_mod, "_load_sigstore", _raise_missing)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    target = tmp_path / "receipt.json"
    target.write_text("{}\n", encoding="utf-8")
    bundle = tmp_path / "receipt.json.sigstore.json"

    rc_att = main(["attest", str(target), "--bundle", str(bundle)])
    err_att = capsys.readouterr().err
    assert rc_att == 2
    assert 'pip install "foldguard[attest]"' in err_att
    err_att.encode("cp1252")

    rc_vb = main(
        [
            "verify-bundle",
            str(target),
            "--bundle",
            str(bundle),
            "--cert-identity",
            TAG_IDENTITY,
            "--cert-oidc-issuer",
            GITHUB_ISSUER,
        ]
    )
    err_vb = capsys.readouterr().err
    assert rc_vb == 2
    assert 'pip install "foldguard[attest]"' in err_vb
    err_vb.encode("cp1252")


def test_attest_outside_ci_exits_2_with_exact_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    target = tmp_path / "receipt.json"
    target.write_text("{}\n", encoding="utf-8")
    bundle = tmp_path / "receipt.json.sigstore.json"

    rc = main(["attest", str(target), "--bundle", str(bundle)])
    err = capsys.readouterr().err
    assert rc == 2
    assert (
        "attest runs only in CI. Keyless signing from a personal machine publishes "
        "the signer's email permanently in the public Rekor log."
    ) in err
    assert not bundle.exists()
    err.encode("cp1252")


def test_verify_bundle_has_no_regex_option() -> None:
    parser = build_parser()
    # Confirm no --cert-identity-regexp or similar regex option exists on verify-bundle
    help_text = parser.format_help()
    assert "verify-bundle" in help_text
    rc = main(
        [
            "verify-bundle",
            "a.json",
            "--bundle",
            "a.sigstore.json",
            "--cert-identity-regexp",
            ".*",
        ]
    )
    assert rc == 2


def test_attest_and_verify_bundle_receipt_and_campaign_with_mocked_sigstore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_ss = _make_fake_sigstore(signed_identity=TAG_IDENTITY, signed_issuer=GITHUB_ISSUER)
    monkeypatch.setattr(attest_mod, "_load_sigstore", lambda: fake_ss)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    af3_in = REAL / "af3_kras_g12c_sotorasib.json"
    sha_in, _ = sha256_file(af3_in)

    # 1. Seal a real AF3 receipt and attest it in CI
    receipt_path = tmp_path / "af3_receipt.json"
    receipt_bundle = tmp_path / "af3_receipt.json.sigstore.json"
    assert main(["seal", "--input", str(af3_in), "--sealed-at", FIXED_TS, "--out", str(receipt_path)]) == 0
    _ = capsys.readouterr()

    rc_att = main(["attest", str(receipt_path), "--bundle", str(receipt_bundle)])
    out_att = capsys.readouterr().out
    assert rc_att == 0
    assert out_att.splitlines()[0].startswith("ATTESTED")
    out_att.encode("cp1252")
    raw_b = receipt_bundle.read_bytes()
    assert raw_b.endswith(b"\n") and b"\r\n" not in raw_b

    # 2. Correct exact tag identity passes (exit 0)
    rc_ok = main(
        [
            "verify-bundle",
            str(receipt_path),
            "--bundle",
            str(receipt_bundle),
            "--cert-identity",
            TAG_IDENTITY,
            "--cert-oidc-issuer",
            GITHUB_ISSUER,
        ]
    )
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert out_ok.splitlines()[0].startswith("BUNDLE_VERIFIED")
    assert "receipt_hash pre-check intact" in out_ok
    out_ok.encode("cp1252")

    # 3. Fork identity MUST fail (exit 1)
    rc_fork = main(
        [
            "verify-bundle",
            str(receipt_path),
            "--bundle",
            str(receipt_bundle),
            "--cert-identity",
            FORK_IDENTITY,
            "--cert-oidc-issuer",
            GITHUB_ISSUER,
        ]
    )
    out_fork = capsys.readouterr().out
    assert rc_fork == 1
    assert out_fork.splitlines()[0].startswith("BUNDLE_VERIFICATION_FAILED")
    out_fork.encode("cp1252")

    # 4. Wrong git ref (@refs/heads/main vs @refs/tags/v0.3.0) MUST fail (exit 1)
    rc_ref = main(
        [
            "verify-bundle",
            str(receipt_path),
            "--bundle",
            str(receipt_bundle),
            "--cert-identity",
            MAIN_IDENTITY,
            "--cert-oidc-issuer",
            GITHUB_ISSUER,
        ]
    )
    _ = capsys.readouterr()
    assert rc_ref == 1

    # 5. Tampered receipt without updating receipt_hash -> caught by receipt_hash pre-check (exit 1)
    orig_receipt_bytes = receipt_path.read_bytes()
    tampered = json.loads(orig_receipt_bytes.decode("utf-8"))
    tampered["run_metadata"]["model_version"] = "edited"
    receipt_path.write_bytes(format_receipt_pretty(tampered).encode("utf-8"))

    rc_t1 = main(
        [
            "verify-bundle",
            str(receipt_path),
            "--bundle",
            str(receipt_bundle),
            "--cert-identity",
            TAG_IDENTITY,
            "--cert-oidc-issuer",
            GITHUB_ISSUER,
        ]
    )
    out_t1 = capsys.readouterr().out
    assert rc_t1 == 1
    assert "receipt integrity pre-check failed" in out_t1

    # 6. Tampered receipt WITH recomputed receipt_hash (defeats v0.2.0 hash-only check,
    #    but MUST be caught by Sigstore bundle verification -> exit 1)
    tampered["receipt_hash"] = compute_receipt_hash(tampered)
    receipt_path.write_bytes(format_receipt_pretty(tampered).encode("utf-8"))
    rc_t2 = main(
        [
            "verify-bundle",
            str(receipt_path),
            "--bundle",
            str(receipt_bundle),
            "--cert-identity",
            TAG_IDENTITY,
            "--cert-oidc-issuer",
            GITHUB_ISSUER,
        ]
    )
    out_t2 = capsys.readouterr().out
    assert rc_t2 == 1
    assert "sigstore verification failed" in out_t2

    # 7. Campaign.json attestation + verification (passes on exact identity, fails on tampered campaign_id)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "campaign_name": "attested_campaign",
                "model": "af3",
                "model_version": "3.0.4",
                "weights_sha256": "a" * 64,
                "planned_runs": [{"run_id": "run-01", "input_sha256": sha_in, "seed": 42}],
            }
        ),
        encoding="utf-8",
    )
    camp_path = tmp_path / "campaign.json"
    camp_bundle = tmp_path / "campaign.json.sigstore.json"
    assert main(["campaign", "init", "--plan", str(plan_path), "--out", str(camp_path), "--created-at", FIXED_TS]) == 0
    assert main(["attest", str(camp_path), "--bundle", str(camp_bundle)]) == 0
    _ = capsys.readouterr()

    rc_camp_ok = main(
        [
            "verify-bundle",
            str(camp_path),
            "--bundle",
            str(camp_bundle),
            "--cert-identity",
            TAG_IDENTITY,
            "--cert-oidc-issuer",
            GITHUB_ISSUER,
        ]
    )
    out_camp_ok = capsys.readouterr().out
    assert rc_camp_ok == 0
    assert "campaign_id pre-check intact" in out_camp_ok

    # Tamper campaign.json plan without updating campaign_id -> caught by campaign_id pre-check (exit 1)
    bad_camp = json.loads(camp_path.read_text(encoding="utf-8"))
    bad_camp["plan"]["campaign_name"] = "rewritten_after_the_fact"
    camp_path.write_bytes(format_receipt_pretty(bad_camp).encode("utf-8"))
    rc_camp_bad = main(
        [
            "verify-bundle",
            str(camp_path),
            "--bundle",
            str(camp_bundle),
            "--cert-identity",
            TAG_IDENTITY,
            "--cert-oidc-issuer",
            GITHUB_ISSUER,
        ]
    )
    out_camp_bad = capsys.readouterr().out
    assert rc_camp_bad == 1
    assert "campaign integrity pre-check failed" in out_camp_bad
