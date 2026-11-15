"""
DataPilot OS — Adversarial Security Boundaries & Air-Gapped Isolation Test Suite.
Validates offline licensing cryptographic integrity, bit-flipped signature tampering,
payload manipulation, clock and expiration anomalies, hardware fingerprint spoofing,
directory traversal containment, and 100% offline air-gapped network isolation.
"""
from __future__ import annotations

import base64
import json
import os
import socket
import time
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.licensing.node_license import (
    DEFAULT_MASTER_KEY,
    LicenseFormatError,
    LicensePayload,
    LicenseTier,
    LicenseValidationResult,
    NodeLicenseEngine,
    get_hardware_fingerprint,
)
from backend.main import app
from backend.server_daemon import (
    LicenseEnforcementError,
    ServerDaemon,
    ServerDaemonConfig,
)


@pytest.fixture
def master_key() -> str:
    """Deterministic HMAC master key for test token generation."""
    return "datapilot_adversarial_sec_test_key_offline_2026"


@pytest.fixture
def engine(master_key: str) -> NodeLicenseEngine:
    """Isolated NodeLicenseEngine instance configured with test key."""
    return NodeLicenseEngine(master_key=master_key)


@pytest.fixture
def local_fp() -> str:
    """Canonical local hardware fingerprint."""
    return get_hardware_fingerprint()


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """FastAPI TestClient for black-box API boundary testing."""
    with TestClient(app) as test_client:
        yield test_client


# ==============================================================================
# Task 1: Air-Gapped License Tampering, Expiration, & Hardware Spoofing Tests
# ==============================================================================

class TestLicenseCryptographicTampering:
    """Adversarial tests attacking offline HMAC-SHA256 signatures and payload integrity."""

    def test_adversarial_license_signature_bit_flip(self, engine: NodeLicenseEngine, local_fp: str):
        """
        Generates a valid ENTERPRISE_NODE license token. Modifies a single hex character
        in the signature string. Asserts verify_license returns valid=False, tampered=True,
        and reason='SIGNATURE_MISMATCH'.
        """
        now = int(time.time())
        token = engine.generate_license(
            customer_id="ADVERSARIAL-CORP-01",
            customer_name="Adversarial Corp",
            node_fingerprint=local_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=16,
            expires_at=now + 86400 * 30,
        )

        parts = token.split(".")
        assert len(parts) == 2
        payload_b64, sig = parts[0], parts[1]

        # Flip a single character in the signature (e.g. toggle last hex char)
        flipped_char = "0" if sig[-1] != "0" else "1"
        tampered_sig = sig[:-1] + flipped_char
        tampered_token = f"{payload_b64}.{tampered_sig}"

        res = engine.verify_license(tampered_token, current_fingerprint=local_fp)
        assert res.valid is False, "Bit-flipped signature must fail cryptographic validation"
        assert res.tampered is True, "Altered signature must be flagged as tampered"
        assert res.reason == "SIGNATURE_MISMATCH", f"Expected SIGNATURE_MISMATCH, got {res.reason}"

    def test_adversarial_license_payload_tampering(self, engine: NodeLicenseEngine, local_fp: str):
        """
        Modifies payload fields without re-signing (privilege escalation attacks):
        - Elevating tier from COMMUNITY to ENTERPRISE_NODE
        - Increasing max_workers from 1 to 64
        - Altering customer_id or customer_name
        Asserts verification fails immediately with tampered=True.
        """
        now = int(time.time())
        token = engine.generate_license(
            customer_id="HONEST-CLIENT-001",
            customer_name="Honest Client Inc",
            node_fingerprint=local_fp,
            tier=LicenseTier.COMMUNITY,
            max_workers=1,
            expires_at=now + 86400 * 7,
        )

        parts = token.split(".")
        payload_b64, sig = parts[0], parts[1]

        # Decode valid payload JSON
        padding = (4 - len(payload_b64) % 4) % 4
        raw_json = base64.urlsafe_b64decode(payload_b64 + ("=" * padding)).decode("utf-8")
        data = json.loads(raw_json)

        # Hostile modifications: elevate tier and workers
        data["tier"] = "ENTERPRISE_NODE"
        data["max_workers"] = 64
        data["customer_id"] = "PIRATE-007"

        tampered_json = json.dumps(data, sort_keys=True, separators=(",", ":"))
        tampered_b64 = base64.urlsafe_b64encode(tampered_json.encode("utf-8")).decode("utf-8").rstrip("=")
        escalated_token = f"{tampered_b64}.{sig}"

        res = engine.verify_license(escalated_token, current_fingerprint=local_fp)
        assert res.valid is False, "Payload modification without valid signature must fail"
        assert res.tampered is True, "Payload tampering must flag tampered=True"
        assert res.reason == "SIGNATURE_MISMATCH"

    def test_adversarial_malformed_license_format(self, engine: NodeLicenseEngine, tmp_path: Path):
        """
        Feeds truncated base64, random byte strings, and non-JSON tokens to load_license_file()
        and verify_license(). Asserts structured LicenseFormatError without unhandled crashes.
        """
        malformed_inputs = [
            "truncated_base64_without_dot",
            "not_base64_payload???.deadbeef1234",
            "eyJuYW1lIjogInRlc3QifQ",  # missing signature part
            ".only_signature_part_here",
            "part1.part2.part3_too_many_parts",
            "   ",  # empty whitespace
            "bm9uX2pzb25fcGF5bG9hZA.0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",  # non-JSON base64
        ]

        for idx, malformed in enumerate(malformed_inputs):
            # 1. Non-strict load/verify returns structured failure without crashing
            res = engine.validate_license(malformed)
            assert res.valid is False
            assert res.status in ("MALFORMED_TOKEN", "SIGNATURE_MISMATCH")

            # 2. Strict verification raises LicenseFormatError
            file_path = tmp_path / f"malformed_{idx}.license"
            file_path.write_text(malformed, encoding="utf-8")

            with pytest.raises(LicenseFormatError):
                engine.load_license_file(path=file_path, strict=True)

            with pytest.raises(LicenseFormatError):
                engine.verify_license(malformed, strict=True)


class TestLicenseExpirationAndClockTampering:
    """Adversarial tests attacking system timestamps, negative duration, and expired dates."""

    def test_adversarial_license_expired(self, engine: NodeLicenseEngine, local_fp: str):
        """
        Generates license with expires_at in the past (1 hour ago, 30 days ago).
        Asserts verification returns valid=False, reason='LICENSE_EXPIRED'.
        """
        now = int(time.time())
        # Expired 1 hour ago
        token_1h = engine.generate_license(
            customer_id="EXPIRED-01",
            customer_name="Expired 1h Corp",
            node_fingerprint=local_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            issued_at=now - 86400,
            expires_at=now - 3600,
        )
        res_1h = engine.verify_license(token_1h, current_fingerprint=local_fp)
        assert res_1h.valid is False
        assert res_1h.reason == "LICENSE_EXPIRED"

        # Expired 30 days ago
        token_30d = engine.generate_license(
            customer_id="EXPIRED-30D",
            customer_name="Expired 30d Corp",
            node_fingerprint=local_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            issued_at=now - 86400 * 60,
            expires_at=now - 86400 * 30,
        )
        res_30d = engine.verify_license(token_30d, current_fingerprint=local_fp)
        assert res_30d.valid is False
        assert res_30d.reason == "LICENSE_EXPIRED"

    def test_adversarial_license_clock_tampering_future_issued(self, engine: NodeLicenseEngine, local_fp: str):
        """
        Generates license with issued_at set 30 days in the future relative to the system clock.
        Asserts rejection with valid=False, reason='INVALID_TIMESTAMP'.
        """
        now = int(time.time())
        token_future = engine.generate_license(
            customer_id="FUTURE-CLOCK-01",
            customer_name="Future Clock Corp",
            node_fingerprint=local_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            issued_at=now + 86400 * 30,  # 30 days in future
            expires_at=now + 86400 * 60,
        )

        res = engine.verify_license(token_future, current_fingerprint=local_fp)
        assert res.valid is False
        assert res.tampered is True
        assert res.reason == "INVALID_TIMESTAMP"
        assert "future" in res.message.lower()

    def test_adversarial_license_negative_duration(self, engine: NodeLicenseEngine, local_fp: str):
        """
        Generates license where expires_at < issued_at (negative duration anomaly).
        Asserts rejection during validation.
        """
        now = int(time.time())
        token_neg = engine.generate_license(
            customer_id="NEG-DURATION-01",
            customer_name="Negative Duration Corp",
            node_fingerprint=local_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            issued_at=now,
            expires_at=now - 3600,  # expires before it was issued
        )

        res = engine.verify_license(token_neg, current_fingerprint=local_fp)
        assert res.valid is False
        assert res.reason in ("INVALID_TIMESTAMP", "LICENSE_EXPIRED")


class TestHardwareFingerprintSpoofingAndDaemonGating:
    """Adversarial tests verifying node hardware locking and daemon intranet gates."""

    def test_adversarial_license_hardware_mismatch(self, engine: NodeLicenseEngine):
        """
        Generates a license bound to foreign node DPNODE-AAAA... Validates against
        a simulated host machine reporting DPNODE-BBBB...
        Asserts validation returns valid=False, reason='NODE_FINGERPRINT_MISMATCH'.
        """
        now = int(time.time())
        foreign_node = "DPNODE-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        current_node = "DPNODE-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

        token = engine.generate_license(
            customer_id="SPOOF-ATTEMPT-01",
            customer_name="Hardware Spoof Corp",
            node_fingerprint=foreign_node,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=8,
            expires_at=now + 86400 * 30,
        )

        res = engine.verify_license(token, current_fingerprint=current_node)
        assert res.valid is False
        assert res.reason == "NODE_FINGERPRINT_MISMATCH"
        assert "HARDWARE_MISMATCH" in res.message

    def test_adversarial_license_wildcard_evaluation(self, engine: NodeLicenseEngine):
        """
        Verifies that an evaluation/trial license with node_fingerprint='*' successfully
        validates across multiple distinct hardware fingerprints when signature and dates are valid.
        """
        now = int(time.time())
        wildcard_token = engine.generate_license(
            customer_id="TRIAL-MULTI-NODE",
            customer_name="Wildcard Trial Customer",
            node_fingerprint="*",
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=now + 86400 * 14,
        )

        simulated_nodes = [
            "DPNODE-1111111111111111111111111111111111111111111111111111111111111111",
            "DPNODE-2222222222222222222222222222222222222222222222222222222222222222",
            "DPNODE-3333333333333333333333333333333333333333333333333333333333333333",
        ]

        for node_fp in simulated_nodes:
            res = engine.verify_license(wildcard_token, current_fingerprint=node_fp)
            assert res.valid is True
            assert res.status == "VALID"
            assert res.payload is not None
            assert res.payload.node_fingerprint == "*"

    def test_adversarial_server_daemon_intranet_gate(self, engine: NodeLicenseEngine, tmp_path: Path, local_fp: str):
        """
        Tests ServerDaemon.validate_startup_constraints() attempting to bind to 0.0.0.0
        or --intranet-mode under hostile license conditions:
        1. Community license (default / unprovided license)
        2. Expired Enterprise license
        3. Tampered Enterprise license
        Asserts LicenseEnforcementError is raised and daemon fails closed.
        """
        now = int(time.time())

        # Case 1: Community license attempting 0.0.0.0 intranet binding
        config_comm = ServerDaemonConfig(
            host="0.0.0.0",
            port=8011,
            workers=1,
            intranet_mode=False,
            license_file=str(tmp_path / "non_existent.license"),
        )
        daemon_comm = ServerDaemon(config=config_comm, license_engine=engine)
        with pytest.raises(LicenseEnforcementError) as exc_comm:
            daemon_comm.validate_startup_constraints()
        assert "Multi-client intranet hosting requires an active Enterprise Node license" in str(exc_comm.value)

        # Case 2: Expired Enterprise license attempting intranet binding
        expired_file = tmp_path / "expired.license"
        token_expired = engine.generate_license(
            customer_id="CUST-EXPIRED-DAEMON",
            customer_name="Expired Corp",
            node_fingerprint=local_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            issued_at=now - 86400,
            expires_at=now - 3600,
        )
        expired_file.write_text(token_expired, encoding="utf-8")

        config_exp = ServerDaemonConfig(
            host="127.0.0.1",
            port=8011,
            intranet_mode=True,
            license_file=str(expired_file),
        )
        daemon_exp = ServerDaemon(config=config_exp, license_engine=engine)
        with pytest.raises(LicenseEnforcementError) as exc_exp:
            daemon_exp.validate_startup_constraints()
        assert "License validation failed" in str(exc_exp.value)

        # Case 3: Tampered Enterprise license attempting intranet binding
        tampered_file = tmp_path / "tampered.license"
        token_valid = engine.generate_license(
            customer_id="CUST-TAMPER-DAEMON",
            customer_name="Tamper Corp",
            node_fingerprint=local_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=now + 86400,
        )
        parts = token_valid.split(".")
        tampered_token = parts[0] + "." + ("f" * 64)
        tampered_file.write_text(tampered_token, encoding="utf-8")

        config_tamper = ServerDaemonConfig(
            host="0.0.0.0",
            port=8011,
            workers=2,
            intranet_mode=True,
            license_file=str(tampered_file),
        )
        daemon_tamper = ServerDaemon(config=config_tamper, license_engine=engine)
        with pytest.raises(LicenseEnforcementError) as exc_tamper:
            daemon_tamper.validate_startup_constraints()
        assert "License validation failed" in str(exc_tamper.value)
