"""
Adversarial and Unit Test Suite for DataPilot OS Air-Gapped Node License Engine.
Verifies deterministic hardware fingerprinting, HMAC cryptographic signing,
tampering detection, hardware spoofing rejection, expired license handling,
and offline community fallback under hostile boundary conditions.
"""
import base64
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock, mock_open, patch

import pytest

from backend.licensing.node_license import (
    DEFAULT_MASTER_KEY,
    HardwareFingerprintGenerator,
    HardwareIdentityError,
    LicensePayload,
    LicenseTier,
    LicenseValidationResult,
    NodeLicenseEngine,
    get_hardware_fingerprint,
)


class TestHardwareFingerprintGenerator:
    """Test suite for deterministic cross-platform hardware fingerprinting."""

    def test_fingerprint_deterministic_stability(self):
        """Verify repeated calls return the exact same canonical string."""
        fp1 = get_hardware_fingerprint(force_refresh=True)
        fp2 = get_hardware_fingerprint(force_refresh=False)
        fp3 = HardwareFingerprintGenerator.get_hardware_fingerprint(force_refresh=True)
        assert fp1 == fp2 == fp3
        assert isinstance(fp1, str)
        assert len(fp1) > 0

    def test_fingerprint_canonical_format(self):
        """Verify fingerprint conforms strictly to 'DPNODE-<64 hex chars>' (71 chars total)."""
        fp = get_hardware_fingerprint(force_refresh=True)
        assert fp.startswith("DPNODE-"), f"Expected DPNODE- prefix, got: {fp}"
        hex_body = fp[len("DPNODE-"):]
        assert len(hex_body) == 64, f"Expected 64-char hex digest body, got length {len(hex_body)}"
        # Verify hex characters only
        int(hex_body, 16)  # Will raise ValueError if invalid hex

    def test_raw_components_harvest(self):
        """Verify raw components are non-empty and stripped of excess whitespace."""
        components = HardwareFingerprintGenerator.get_raw_components()
        assert "cpu" in components
        assert "mb" in components
        assert "mac" in components
        assert len(components["cpu"]) > 0
        assert len(components["mb"]) > 0
        assert len(components["mac"]) > 0
        assert "\n" not in components["cpu"]
        assert "\r" not in components["mb"]
        assert ":" in components["mac"]

    @patch("platform.system", return_value="Linux")
    @patch("os.path.exists")
    def test_cross_platform_mock_linux(self, mock_exists, mock_system):
        """Verify Linux harvesting with simulated /proc/cpuinfo and /sys/class/dmi/id/product_uuid."""
        cpuinfo_data = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) Platinum 8375C\nSerial\t: 9876543210\n"
        uuid_data = "12345678-ABCD-EF01-2345-6789ABCDEF01\n"

        def exists_side_effect(path):
            return path in ("/proc/cpuinfo", "/sys/class/dmi/id/product_uuid")

        mock_exists.side_effect = exists_side_effect

        with patch("builtins.open", mock_open()) as mocked_file:
            def open_side_effect(file, *args, **kwargs):
                if file == "/proc/cpuinfo":
                    return mock_open(read_data=cpuinfo_data)().file_mock if hasattr(mock_open, "file_mock") else mock_open(read_data=cpuinfo_data)()
                elif file == "/sys/class/dmi/id/product_uuid":
                    return mock_open(read_data=uuid_data)()
                return mock_open()()

            mocked_file.side_effect = open_side_effect

            fp = HardwareFingerprintGenerator.get_hardware_fingerprint(force_refresh=True)
            assert fp.startswith("DPNODE-")
            assert len(fp) == 71

    @patch("platform.system", return_value="Darwin")
    @patch("subprocess.run")
    def test_cross_platform_mock_darwin(self, mock_subprocess, mock_system):
        """Verify macOS harvesting with simulated sysctl and ioreg commands."""
        def subprocess_side_effect(cmd, *args, **kwargs):
            if cmd[0] == "sysctl":
                return subprocess.CompletedProcess(cmd, 0, stdout="Apple M2 Max\n", stderr="")
            elif cmd[0] == "ioreg":
                ioreg_out = '  +-o Root  <class IORegistryEntry>\n      "IOPlatformUUID" = "A1B2C3D4-E5F6-7890-ABCD-EF1234567890"\n'
                return subprocess.CompletedProcess(cmd, 0, stdout=ioreg_out, stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="error")

        mock_subprocess.side_effect = subprocess_side_effect
        fp = HardwareFingerprintGenerator.get_hardware_fingerprint(force_refresh=True)
        assert fp.startswith("DPNODE-")
        assert len(fp) == 71

    @patch("platform.system", return_value="Windows")
    @patch("subprocess.run")
    def test_windows_fallback_on_command_failure(self, mock_subprocess, mock_system):
        """Verify Windows gracefully falls back to platform properties if PowerShell and WMIC fail."""
        mock_subprocess.side_effect = FileNotFoundError("Command not found")

        fp = HardwareFingerprintGenerator.get_hardware_fingerprint(force_refresh=True)
        assert fp.startswith("DPNODE-")
        assert len(fp) == 71

    def test_windows_winreg_direct_harvest(self):
        """Verify Windows winreg direct harvesting reads MachineGuid and BIOS details without subprocess."""
        mock_winreg = MagicMock()
        mock_crypto_key = MagicMock()
        mock_bios_key = MagicMock()

        def open_key_side_effect(hkey, subkey):
            if "Cryptography" in subkey:
                return mock_crypto_key
            elif "BIOS" in subkey:
                return mock_bios_key
            raise FileNotFoundError(f"Key not found: {subkey}")

        mock_winreg.OpenKey.side_effect = open_key_side_effect
        mock_winreg.HKEY_LOCAL_MACHINE = 0x80000002

        def query_val_side_effect(key, val_name):
            if val_name == "MachineGuid":
                return ("12345678-ABCD-EF01-2345-6789ABCDEF01", 1)
            elif val_name == "SystemManufacturer":
                return ("AcmeMotherboards", 1)
            elif val_name == "BaseBoardProduct":
                return ("X99-PRO", 1)
            raise FileNotFoundError(f"Value not found: {val_name}")

        mock_winreg.QueryValueEx.side_effect = query_val_side_effect

        with patch.dict("sys.modules", {"winreg": mock_winreg}):
            res = HardwareFingerprintGenerator._harvest_windows_registry()
            assert res is not None
            assert "12345678-ABCD-EF01-2345-6789ABCDEF01" in res
            assert "AcmeMotherboards" in res
            assert "X99-PRO" in res

    def test_in_memory_fingerprint_caching(self):
        """Verify process-level in-memory caching returns identical fingerprint and avoids re-harvesting."""
        HardwareFingerprintGenerator.clear_cache()
        fp1 = HardwareFingerprintGenerator.get_hardware_fingerprint()

        with patch.object(HardwareFingerprintGenerator, "get_raw_components") as mock_get_comps:
            fp2 = HardwareFingerprintGenerator.get_hardware_fingerprint()
            assert fp1 == fp2
            mock_get_comps.assert_not_called()

    def test_persistent_node_identity_creation_and_reuse(self, tmp_path):
        """Verify persistent node identity file is created and reused when hardware harvesting fails."""
        id_file = tmp_path / "sub" / "node_identity"
        with patch.dict(os.environ, {"DATAPILOT_NODE_IDENTITY_FILE": str(id_file)}):
            node_id_1 = HardwareFingerprintGenerator._get_or_create_persistent_node_identity()
            assert id_file.exists()
            assert node_id_1.startswith("PERSISTENT-NODE-")

            node_id_2 = HardwareFingerprintGenerator._get_or_create_persistent_node_identity()
            assert node_id_1 == node_id_2

    def test_hardware_identity_error_raised_when_unrecoverable(self, tmp_path):
        """Verify HardwareIdentityError is raised when hardware commands fail and persistent identity cannot be written."""
        with patch.object(HardwareFingerprintGenerator, "_harvest_windows_registry", return_value=None), \
             patch("backend.licensing.node_license.run_trusted_helper", side_effect=RuntimeError("Subprocess failed")), \
             patch.object(HardwareFingerprintGenerator, "_get_or_create_persistent_node_identity", side_effect=HardwareIdentityError("Disk full")), \
             patch("platform.node", return_value=""):
            with pytest.raises(HardwareIdentityError):
                HardwareFingerprintGenerator._harvest_windows_uuid()


class TestNodeLicenseGenerationAndValidation:
    """Happy path verification for node license issuance and validation."""

    @pytest.fixture
    def engine(self):
        return NodeLicenseEngine(master_key="test_sovereign_signing_key_secret_2026")

    def test_enterprise_node_happy_path(self, engine):
        """Verify generation and validation of a valid Enterprise Node license token."""
        fp = get_hardware_fingerprint(force_refresh=True)
        now = int(time.time())
        token = engine.generate_license(
            customer_id="CORP-ACME-8821",
            customer_name="Acme Corp Industries",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=8,
            expires_at=now + 86400 * 365,
            features=["intranet_daemon", "multi_client", "duckdb_streaming"],
            issued_at=now,
        )

        res = engine.validate_license(token, current_fingerprint=fp)
        assert res.valid is True
        assert res.status == "VALID"
        assert res.payload is not None
        assert res.payload.customer_id == "CORP-ACME-8821"
        assert res.payload.customer_name == "Acme Corp Industries"
        assert res.payload.tier == LicenseTier.ENTERPRISE_NODE
        assert res.payload.max_workers == 8
        assert res.payload.node_fingerprint == fp
        assert "duckdb_streaming" in res.payload.features

    def test_enterprise_cluster_happy_path(self, engine):
        """Verify Enterprise Cluster license supports high concurrency."""
        fp = get_hardware_fingerprint()
        now = int(time.time())
        token = engine.generate_license(
            customer_id="CORP-GLOBEX-9900",
            customer_name="Globex Financial Systems",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_CLUSTER,
            max_workers=64,
            expires_at=now + 86400 * 730,
        )

        res = engine.validate_license(token, current_fingerprint=fp)
        assert res.valid is True
        assert res.status == "VALID"
        assert res.payload.tier == LicenseTier.ENTERPRISE_CLUSTER
        assert res.payload.max_workers == 64

    def test_wildcard_fingerprint_evaluation_license(self, engine):
        """Verify wildcard '*' node fingerprint validates across diverse simulated machine IDs."""
        now = int(time.time())
        token = engine.generate_license(
            customer_id="EVAL-TRIAL-001",
            customer_name="Proof of Concept Evaluation",
            node_fingerprint="*",
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=now + 86400 * 30,
        )

        # Validate on arbitrary distinct simulated nodes
        for simulated_node in ["DPNODE-1111111111111111", "DPNODE-2222222222222222", "DPNODE-ANY-NODE"]:
            res = engine.validate_license(token, current_fingerprint=simulated_node)
            assert res.valid is True
            assert res.status == "VALID"

    def test_perpetual_license_zero_expiry(self, engine):
        """Verify license with expires_at=0 is treated as perpetual."""
        fp = get_hardware_fingerprint()
        token = engine.generate_license(
            customer_id="PERPETUAL-001",
            customer_name="Sovereign Ministry of Health",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=16,
            expires_at=0,
        )

        res = engine.validate_license(token, current_fingerprint=fp)
        assert res.valid is True
        assert res.status == "VALID"
        assert res.payload.expires_at == 0


class TestAdversarialTamperingAndHostileInputs:
    """Adversarial security tests: signature tampering, payload forgery, clock manipulation."""

    @pytest.fixture
    def engine(self):
        return NodeLicenseEngine(master_key="secret_adversarial_master_key_2026")

    def test_signature_character_mutation(self, engine):
        """Verify that modifying even a single character of the signature causes rejection."""
        fp = get_hardware_fingerprint()
        token = engine.generate_license(
            customer_id="C1",
            customer_name="Test Corp",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 10000,
        )

        parts = token.split(".")
        payload_b64, signature = parts[0], parts[1]

        # Mutate signature's last character
        mutated_char = "0" if signature[-1] != "0" else "1"
        tampered_sig = signature[:-1] + mutated_char
        tampered_token = f"{payload_b64}.{tampered_sig}"

        res = engine.validate_license(tampered_token, current_fingerprint=fp)
        assert res.valid is False
        assert res.status == "TAMPERED_SIGNATURE"
        assert res.payload is None

    def test_payload_tampering_worker_elevation(self, engine):
        """Attacker modifies max_workers from 2 to 64 in the base64 payload without changing signature."""
        fp = get_hardware_fingerprint()
        token = engine.generate_license(
            customer_id="C1",
            customer_name="Test Corp",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=2,
            expires_at=int(time.time()) + 10000,
        )

        payload_b64, signature = token.split(".")
        padding = (4 - len(payload_b64) % 4) % 4
        decoded_json = json.loads(base64.urlsafe_b64decode(payload_b64 + "=" * padding))

        # Tamper payload
        decoded_json["max_workers"] = 64
        tampered_json = json.dumps(decoded_json, sort_keys=True, separators=(",", ":"))
        tampered_b64 = base64.urlsafe_b64encode(tampered_json.encode("utf-8")).decode("utf-8").rstrip("=")
        tampered_token = f"{tampered_b64}.{signature}"

        res = engine.validate_license(tampered_token, current_fingerprint=fp)
        assert res.valid is False
        assert res.status == "TAMPERED_SIGNATURE"

    def test_payload_tampering_tier_elevation(self, engine):
        """Attacker modifies tier from COMMUNITY to ENTERPRISE_CLUSTER."""
        fp = get_hardware_fingerprint()
        token = engine.generate_license(
            customer_id="C1",
            customer_name="Test Corp",
            node_fingerprint=fp,
            tier=LicenseTier.COMMUNITY,
            max_workers=1,
            expires_at=int(time.time()) + 10000,
        )

        payload_b64, signature = token.split(".")
        padding = (4 - len(payload_b64) % 4) % 4
        decoded_json = json.loads(base64.urlsafe_b64decode(payload_b64 + "=" * padding))

        decoded_json["tier"] = LicenseTier.ENTERPRISE_CLUSTER.value
        tampered_json = json.dumps(decoded_json, sort_keys=True, separators=(",", ":"))
        tampered_b64 = base64.urlsafe_b64encode(tampered_json.encode("utf-8")).decode("utf-8").rstrip("=")
        tampered_token = f"{tampered_b64}.{signature}"

        res = engine.validate_license(tampered_token, current_fingerprint=fp)
        assert res.valid is False
        assert res.status == "TAMPERED_SIGNATURE"

    def test_hardware_spoofing_mismatch(self, engine):
        """A license valid for node DPNODE-1111... must fail when mounted on node DPNODE-2222..."""
        legit_fp = "DPNODE-1111111111111111111111111111111111111111111111111111111111111111"
        spoofed_fp = "DPNODE-2222222222222222222222222222222222222222222222222222222222222222"

        token = engine.generate_license(
            customer_id="CORP-SPOOF-01",
            customer_name="Bound Machine",
            node_fingerprint=legit_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=8,
            expires_at=int(time.time()) + 50000,
        )

        res = engine.validate_license(token, current_fingerprint=spoofed_fp)
        assert res.valid is False
        assert res.status == "HARDWARE_MISMATCH"
        assert legit_fp in res.message
        assert spoofed_fp in res.message

    def test_expired_license_rejection(self, engine):
        """License expired 1 hour ago must be rejected."""
        fp = get_hardware_fingerprint()
        now = int(time.time())
        token = engine.generate_license(
            customer_id="EXPIRED-01",
            customer_name="Lapsed Corp",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=now - 3600,  # 1 hour ago
        )

        res = engine.validate_license(token, current_fingerprint=fp)
        assert res.valid is False
        assert res.status == "EXPIRED"
        assert res.payload is not None

    def test_future_clock_tampering_rejection(self, engine):
        """License issued 24 hours in the future (client rolled back system clock) must fail."""
        fp = get_hardware_fingerprint()
        now = int(time.time())
        token = engine.generate_license(
            customer_id="FUTURE-CLOCK-01",
            customer_name="Time Traveler Corp",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=now + 86400 * 30,
            issued_at=now + 86400,  # 1 day in the future
        )

        res = engine.validate_license(token, current_fingerprint=fp)
        assert res.valid is False
        assert res.status == "INVALID_TIMESTAMP"

    def test_mismatched_signing_key(self, engine):
        """Valid token signed with Key A rejected by validator configured with Key B."""
        fp = get_hardware_fingerprint()
        foreign_engine = NodeLicenseEngine(master_key="foreign_unauthorized_key_9999")
        token = foreign_engine.generate_license(
            customer_id="ROGUE-01",
            customer_name="Rogue Issuer",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=8,
            expires_at=int(time.time()) + 10000,
        )

        res = engine.validate_license(token, current_fingerprint=fp)
        assert res.valid is False
        assert res.status == "TAMPERED_SIGNATURE"

    @pytest.mark.parametrize(
        "malformed_input",
        [
            "",
            "   ",
            "not_a_valid_token_at_all",
            "part1.part2.part3",
            ".signature_only",
            "payload_only.",
            "???badbase64???.abcdef",
            "eyJuYW1lIjogInRlc3QifQ.sig",  # Missing mandatory payload fields
            "null",
            "'; DROP TABLE licenses; --.sig",
            "payload\x00corrupt.signature",
            "a" * 500 + "." + "b" * 64,
        ],
    )
    def test_malformed_tokens_boundary_cases(self, engine, malformed_input):
        """Hostile inputs and malformed strings must fail safely without raising unhandled exceptions."""
        res = engine.validate_license(malformed_input)
        assert res.valid is False
        assert res.status == "MALFORMED_TOKEN"

    def test_extreme_scale_oversized_token(self, engine):
        """Hostile oversized payload (100k characters) must be handled safely without crashing."""
        huge_token = ("a" * 100000) + "." + ("b" * 64)
        res = engine.validate_license(huge_token)
        assert res.valid is False
        assert res.status == "MALFORMED_TOKEN"


class TestCommunityDefaultAndFilePersistence:
    """Test suite for file loading, saving, and community license fallback."""

    @pytest.fixture
    def engine(self):
        return NodeLicenseEngine(master_key="file_persistence_key_2026")

    def test_load_license_file_missing_defaults_to_community(self, engine, tmp_path):
        """Missing license file safely falls back to perpetual Community license."""
        non_existent_file = tmp_path / "non_existent.license"
        res = engine.load_license_file(path=non_existent_file)
        assert res.valid is True
        assert res.status == "COMMUNITY_DEFAULT"
        assert res.payload is not None
        assert res.payload.tier == LicenseTier.COMMUNITY
        assert res.payload.max_workers == 1
        assert res.payload.node_fingerprint == "*"

    def test_save_and_load_license_file_roundtrip(self, engine, tmp_path):
        """Verify token persistence to disk and roundtrip reloading."""
        fp = get_hardware_fingerprint()
        now = int(time.time())
        token = engine.generate_license(
            customer_id="CORP-LOCAL-FILE",
            customer_name="Local Disk Corp",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=12,
            expires_at=now + 100000,
        )

        target_file = tmp_path / "subfolder" / "node.license"
        saved_path = engine.save_license_file(token, path=target_file)
        assert saved_path.exists()
        assert saved_path.is_file()

        loaded_res = engine.load_license_file(path=saved_path, current_fingerprint=fp)
        assert loaded_res.valid is True
        assert loaded_res.status == "VALID"
        assert loaded_res.payload.customer_id == "CORP-LOCAL-FILE"
        assert loaded_res.payload.max_workers == 12

    def test_load_license_file_corrupted_garbage(self, engine, tmp_path):
        """Corrupted license file fails loudly and refuses to authenticate as Enterprise or Community."""
        corrupted_file = tmp_path / "corrupted.license"
        corrupted_file.write_text("CORRUPTED_GARBAGE_PAYLOAD", encoding="utf-8")

        res = engine.load_license_file(path=corrupted_file)
        assert res.valid is False
        assert res.status == "MALFORMED_TOKEN"

    def test_load_license_file_empty_file(self, engine, tmp_path):
        """Empty license file fails loudly with MALFORMED_TOKEN."""
        empty_file = tmp_path / "empty.license"
        empty_file.write_text("", encoding="utf-8")

        res = engine.load_license_file(path=empty_file)
        assert res.valid is False
        assert res.status == "MALFORMED_TOKEN"

    def test_load_license_file_tampered_token_in_file(self, engine, tmp_path):
        """File containing a tampered token is rejected with TAMPERED_SIGNATURE."""
        fp = get_hardware_fingerprint()
        token = engine.generate_license(
            customer_id="FILE-TAMPER-01",
            customer_name="Tampered File Corp",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 10000,
        )
        # Corrupt signature in file
        parts = token.split(".")
        corrupted_token = parts[0] + "." + ("0" * 64)
        tampered_file = tmp_path / "tampered.license"
        tampered_file.write_text(corrupted_token, encoding="utf-8")

        res = engine.load_license_file(path=tampered_file, current_fingerprint=fp)
        assert res.valid is False
        assert res.status == "TAMPERED_SIGNATURE"

    def test_env_var_license_path(self, engine, tmp_path, monkeypatch):
        """Verify DATAPILOT_LICENSE_FILE environment variable resolution."""
        fp = get_hardware_fingerprint()
        token = engine.generate_license(
            customer_id="ENV-TEST-01",
            customer_name="Env Var Corp",
            node_fingerprint=fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=6,
            expires_at=int(time.time()) + 10000,
        )
        env_file = tmp_path / "env_node.license"
        env_file.write_text(token, encoding="utf-8")

        monkeypatch.setenv("DATAPILOT_LICENSE_FILE", str(env_file))
        res = engine.load_license_file(current_fingerprint=fp)
        assert res.valid is True
        assert res.status == "VALID"
        assert res.payload.customer_id == "ENV-TEST-01"
