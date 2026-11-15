"""
DataPilot OS — Adversarial Security Boundaries & Air-Gapped Isolation Test Suite.
Validates offline licensing cryptographic integrity, bit-flipped signature tampering,
payload manipulation, clock and expiration anomalies, hardware fingerprint spoofing,
directory traversal containment, and 100% offline air-gapped network isolation.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.api.datasets import connect_local_dataset
from backend.ds_engine.execution_receipt import (
    create_execution_receipt,
    verify_receipt,
)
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
    """FastAPI TestClient for black-box API boundary testing with transparent authentication."""
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    with TestClient(app) as test_client:
        if token:
            test_client.headers.update({"Authorization": f"Bearer {token}"})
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


# ==============================================================================
# Task 2: Directory Traversal Containment & Air-Gapped Network Isolation Tests
# ==============================================================================

class TestDirectoryTraversalContainment:
    """Adversarial tests validating path sanitization and directory traversal containment."""

    def test_adversarial_traversal_relative_parent_escape(self, client: TestClient):
        """
        Submits relative paths escaping working directories (../../../../etc/passwd,
        ..\\..\\Windows\\System32\\drivers\\etc\\hosts) to /api/datasets/connect and
        /api/datasets/excel-sheets. Asserts requests fail cleanly with 400/404 and
        do not disclose sensitive operating system file contents.
        """
        hostile_paths = [
            "../../../../etc/passwd",
            "../../../../../../etc/shadow",
            r"..\..\..\..\Windows\System32\drivers\etc\hosts",
            r"..\..\Windows\System32\config\SAM",
            "../../Windows/win.ini",
        ]

        for path in hostile_paths:
            # 1. Test POST /api/datasets/connect
            res_connect = client.post(
                "/api/datasets/connect",
                json={"source_type": "local_file", "file_path": path},
            )
            assert res_connect.status_code in (400, 404), (
                f"Path traversal '{path}' on /api/datasets/connect must fail with 400 or 404, got {res_connect.status_code}"
            )
            # Ensure no system file contents are leaked in response
            assert "root:x:0:0" not in res_connect.text
            assert "127.0.0.1" not in res_connect.text or "prohibited" in res_connect.text.lower()

            # 2. Test GET /api/datasets/excel-sheets
            res_sheets = client.get("/api/datasets/excel-sheets", params={"file_path": path})
            assert res_sheets.status_code in (400, 404), (
                f"Path traversal '{path}' on /api/datasets/excel-sheets must fail with 400 or 404, got {res_sheets.status_code}"
            )

    def test_adversarial_traversal_url_encoded(self, client: TestClient):
        """
        Submits URL-encoded traversal payloads (%2e%2e%2f, %252e%252e%252f) to dataset routes.
        Asserts path resolution blocks directory escaping with 400 or 404.
        """
        encoded_payloads = [
            "%2e%2e%2f%2e%2e%2fetc%2fpasswd",
            "%252e%252e%252f%252e%252e%252fetc%2fpasswd",
            "..%2f..%2fWindows%2fSystem32%2fdrivers%2fetc%2fhosts",
            "%2e%2e%5c%2e%2e%5cWindows%5cSystem32",
        ]

        for encoded in encoded_payloads:
            res_connect = client.post(
                "/api/datasets/connect",
                json={"source_type": "local_file", "file_path": encoded},
            )
            assert res_connect.status_code in (400, 404)

            res_sheets = client.get("/api/datasets/excel-sheets", params={"file_path": encoded})
            assert res_sheets.status_code in (400, 404)

    def test_adversarial_traversal_null_byte_injection(self, client: TestClient):
        """
        Submits null-byte poisoned paths (e.g. sample.csv\\x00.exe, valid.parquet\\x00/../../etc/shadow)
        to dataset routes. Asserts clean validation rejection with 400 Bad Request without unhandled 500 crashes.
        """
        null_payloads = [
            "sample.csv\x00.exe",
            "valid.parquet\x00/../../etc/shadow",
            "dataset.xlsx\x00\x00malicious",
            r"C:\safe_folder\data.csv" + "\x00" + r"\..\..\Windows\System32",
        ]

        for null_p in null_payloads:
            # POST /api/datasets/connect
            res_connect = client.post(
                "/api/datasets/connect",
                json={"source_type": "local_file", "file_path": null_p},
            )
            assert res_connect.status_code == 400, (
                f"Null-byte path '{null_p}' must return 400 Bad Request, got {res_connect.status_code}"
            )
            detail = str(res_connect.json())
            assert "null" in detail.lower() or "invalid" in detail.lower()

            # GET /api/datasets/excel-sheets
            res_sheets = client.get("/api/datasets/excel-sheets", params={"file_path": null_p})
            assert res_sheets.status_code == 400, (
                f"Null-byte path on /api/datasets/excel-sheets must return 400, got {res_sheets.status_code}"
            )

    def test_adversarial_traversal_folder_reconciler(self, client: TestClient):
        """
        Submits hostile folder paths with traversal to the folder reconciler endpoint
        (/api/workflows/reconcile-folder). Asserts folder validation restricts scanning to legitimate directories.
        """
        hostile_folders = [
            "../../../../etc",
            r"..\..\..\..\Windows\System32",
            "folder\x00injection",
            "%2e%2e%2f%2e%2e%2fetc",
            "non_existent_folder_xyz_123456",
        ]

        for folder in hostile_folders:
            res = client.post(
                "/api/workflows/reconcile-folder",
                json={"folder_path": folder, "recursive": False},
            )
            assert res.status_code == 400, (
                f"Hostile folder path '{folder}' must return 400 Bad Request, got {res.status_code}"
            )
            detail = str(res.json()).lower()
            assert any(term in detail for term in ("prohibited", "not exist", "invalid", "null", "directory"))


class TestOfflineAirGappedNetworkIsolation:
    """Adversarial tests empirically verifying 100% offline air-gapped isolation with zero outbound telemetry."""

    def test_adversarial_air_gap_zero_network_calls(
        self,
        monkeypatch,
        tmp_path: Path,
        engine: NodeLicenseEngine,
    ):
        """
        Monkeypatches socket.socket.connect, socket.create_connection, socket.getaddrinfo,
        and HTTP client libraries to raise RuntimeError('Air-gapped security violation').
        Executes full license verification, hardware fingerprint generation, dataset connection,
        dataset profiling, and cryptographic execution receipt generation and verification.
        Asserts all operations succeed with zero network errors.
        """
        def forbidden_network_call(*args, **kwargs):
            raise RuntimeError("Air-gapped security violation: external network connection attempted")

        # Intercept socket operations
        monkeypatch.setattr(socket.socket, "connect", forbidden_network_call)
        monkeypatch.setattr(socket, "create_connection", forbidden_network_call)
        monkeypatch.setattr(socket, "getaddrinfo", forbidden_network_call)

        # Intercept standard HTTP clients
        monkeypatch.setattr(http.client.HTTPConnection, "connect", forbidden_network_call)
        monkeypatch.setattr(http.client.HTTPSConnection, "connect", forbidden_network_call)
        monkeypatch.setattr(urllib.request, "urlopen", forbidden_network_call)

        # 1. Harvest deterministic hardware fingerprint offline
        fp = get_hardware_fingerprint(force_refresh=True)
        assert fp.startswith("DPNODE-"), f"Hardware fingerprint must have canonical DPNODE prefix, got {fp}"

        # 2. Issue and cryptographically verify offline license
        now = int(time.time())
        token = engine.generate_license(
            customer_id="AIRGAP-ISOLATION-01",
            customer_name="Sovereign Node Corp",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=8,
            expires_at=now + 86400 * 365,
        )
        res_lic = engine.verify_license(token, current_fingerprint=fp)
        assert res_lic.valid is True
        assert res_lic.tampered is False
        assert res_lic.status == "VALID"

        # 3. Create local dataset in isolated tmp_path and connect/profile offline
        sample_csv = tmp_path / "airgap_dataset.csv"
        df_original = pd.DataFrame({
            "record_id": [f"REC-{i:04d}" for i in range(120)],
            "amount": [round(float(i * 15.75), 2) for i in range(120)],
            "region": ["North" if i % 3 == 0 else "South" if i % 3 == 1 else "East" for i in range(120)],
            "is_verified": [bool(i % 2 == 0) for i in range(120)],
        })
        df_original.to_csv(sample_csv, index=False)

        entry, df_loaded, profile_res = connect_local_dataset(str(sample_csv))
        assert entry is not None
        assert len(df_loaded) == 120
        assert profile_res["row_count"] == 120
        assert profile_res["column_count"] == 4
        assert "profile_summary" in profile_res

        # 4. Generate verifiable execution receipt with HMAC signature offline
        receipt = create_execution_receipt(
            task_name="Air-Gapped Sovereign Ingestion & Profiling",
            capability="TABULAR_INGESTION",
            input_df=df_loaded,
            dataset_id=entry.dataset_id,
            dataset_name=entry.name,
            code="df = pd.read_csv('airgap_dataset.csv')\nprofile = profiler.profile(df)",
            status="SUCCESS",
        )
        assert receipt.receipt_id is not None
        assert receipt.signature is not None and len(receipt.signature) == 64
        assert receipt.payload_hash is not None and len(receipt.payload_hash) == 64

        # 5. Cryptographically verify execution receipt signature offline
        verification = verify_receipt(receipt)
        assert verification.valid is True
        assert verification.tampered is False

