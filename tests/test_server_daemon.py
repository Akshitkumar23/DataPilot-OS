"""
DataPilot OS — Server Daemon & Enterprise CLI Test Suite.
Adversarial and integration tests for headless private server daemon execution,
intranet license gating, worker concurrency clamping, REST API endpoints, and CLI management.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.cli import create_cli_parser, main
from backend.licensing.node_license import (
    DEFAULT_MASTER_KEY,
    LicenseTier,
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
def test_master_key() -> str:
    return "test_daemon_master_key_9876543210_offline"


@pytest.fixture
def current_fp() -> str:
    return get_hardware_fingerprint()


@pytest.fixture
def temp_license_file(tmp_path: Path) -> Path:
    return tmp_path / "node.license"


class TestServerDaemonConstraints:
    """Test suite for offline startup constraints, intranet gating, and concurrency limits."""

    def test_localhost_community_default_allows_single_worker(self, temp_license_file: Path):
        """When no enterprise license exists, localhost with 1 worker is permitted under Community tier."""
        config = ServerDaemonConfig(
            host="127.0.0.1",
            port=8011,
            workers=1,
            intranet_mode=False,
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config)
        res = daemon.validate_startup_constraints()

        assert res.valid is True
        assert res.status == "COMMUNITY_DEFAULT"
        assert daemon.config.workers == 1

    def test_localhost_community_clamps_excess_workers_to_one(self, temp_license_file: Path):
        """Community tier is strictly locked to 1 worker; configuring >1 workers is clamped to 1."""
        config = ServerDaemonConfig(
            host="127.0.0.1",
            port=8011,
            workers=8,
            intranet_mode=False,
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config)
        res = daemon.validate_startup_constraints()

        assert res.valid is True
        assert daemon.config.workers == 1, "Excess workers on Community tier must be clamped to 1"

    def test_intranet_0000_rejects_community_license(self, temp_license_file: Path):
        """Binding to 0.0.0.0 under Community license must raise LicenseEnforcementError."""
        config = ServerDaemonConfig(
            host="0.0.0.0",
            port=8011,
            workers=1,
            intranet_mode=False,
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config)

        with pytest.raises(LicenseEnforcementError) as exc_info:
            daemon.validate_startup_constraints()

        assert "Multi-client intranet hosting requires an active Enterprise Node license" in str(exc_info.value)

    def test_explicit_intranet_mode_rejects_community_license(self, temp_license_file: Path):
        """Explicit intranet_mode=True on localhost under Community tier must raise LicenseEnforcementError."""
        config = ServerDaemonConfig(
            host="127.0.0.1",
            port=8011,
            workers=1,
            intranet_mode=True,
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config)

        with pytest.raises(LicenseEnforcementError) as exc_info:
            daemon.validate_startup_constraints()

        assert "Multi-client intranet hosting requires an active Enterprise Node license" in str(exc_info.value)

    def test_non_loopback_ip_rejects_community_license(self, temp_license_file: Path):
        """Binding to LAN IP (e.g. 192.168.1.100) under Community tier must be recognized as intranet and rejected."""
        config = ServerDaemonConfig(
            host="192.168.1.100",
            port=8011,
            workers=1,
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config)

        with pytest.raises(LicenseEnforcementError) as exc_info:
            daemon.validate_startup_constraints()

        assert "Multi-client intranet hosting requires an active Enterprise Node license" in str(exc_info.value)

    def test_enterprise_node_permits_intranet_and_multi_workers(
        self, temp_license_file: Path, current_fp: str, test_master_key: str
    ):
        """Enterprise Node license allows binding to 0.0.0.0 and running licensed multi-workers."""
        engine = NodeLicenseEngine(master_key=test_master_key)
        token = engine.generate_license(
            customer_id="CUST-CORP-101",
            customer_name="Acme Intranet Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=8,
            expires_at=int(time.time()) + 86400 * 30,
            features=["intranet_daemon", "multi_client"],
        )
        temp_license_file.write_text(token, encoding="utf-8")

        config = ServerDaemonConfig(
            host="0.0.0.0",
            port=8011,
            workers=4,
            intranet_mode=True,
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config, license_engine=engine)
        res = daemon.validate_startup_constraints()

        assert res.valid is True
        assert res.payload.tier == LicenseTier.ENTERPRISE_NODE
        assert daemon.config.workers == 4

    def test_worker_concurrency_clamping_to_license_maximum(
        self, temp_license_file: Path, current_fp: str, test_master_key: str
    ):
        """Configuring 32 workers when license allows 8 must clamp to 8 without crashing."""
        engine = NodeLicenseEngine(master_key=test_master_key)
        token = engine.generate_license(
            customer_id="CUST-CLAMP",
            customer_name="Concurrency Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=8,
            expires_at=int(time.time()) + 86400 * 30,
        )
        temp_license_file.write_text(token, encoding="utf-8")

        config = ServerDaemonConfig(
            host="0.0.0.0",
            port=8011,
            workers=32,
            intranet_mode=True,
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config, license_engine=engine)
        res = daemon.validate_startup_constraints()

        assert res.valid is True
        assert daemon.config.workers == 8, "Workers must be clamped to the licensed max_workers (8)"

    def test_expired_enterprise_license_raises_enforcement_error(
        self, temp_license_file: Path, current_fp: str, test_master_key: str
    ):
        """Starting daemon with an expired Enterprise license file must raise LicenseEnforcementError."""
        engine = NodeLicenseEngine(master_key=test_master_key)
        expired_token = engine.generate_license(
            customer_id="CUST-EXPIRED",
            customer_name="Old Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) - 3600,
            issued_at=int(time.time()) - 7200,
        )
        temp_license_file.write_text(expired_token, encoding="utf-8")

        config = ServerDaemonConfig(
            host="0.0.0.0",
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config, license_engine=engine)

        with pytest.raises(LicenseEnforcementError) as exc_info:
            daemon.validate_startup_constraints()

        assert "EXPIRED" in str(exc_info.value)

    def test_tampered_signature_raises_enforcement_error(
        self, temp_license_file: Path, current_fp: str, test_master_key: str
    ):
        """Starting daemon with a tampered signature must raise LicenseEnforcementError."""
        engine = NodeLicenseEngine(master_key=test_master_key)
        token = engine.generate_license(
            customer_id="CUST-TAMPER",
            customer_name="Tamper Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 86400,
        )
        # Flip last signature character
        tampered_token = token[:-1] + ("0" if token[-1] != "0" else "1")
        temp_license_file.write_text(tampered_token, encoding="utf-8")

        config = ServerDaemonConfig(
            host="0.0.0.0",
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config, license_engine=engine)

        with pytest.raises(LicenseEnforcementError) as exc_info:
            daemon.validate_startup_constraints()

        assert "TAMPERED_SIGNATURE" in str(exc_info.value)

    def test_hardware_mismatch_raises_enforcement_error(
        self, temp_license_file: Path, test_master_key: str
    ):
        """Starting daemon with a license bound to another hardware node must raise LicenseEnforcementError."""
        engine = NodeLicenseEngine(master_key=test_master_key)
        foreign_fp = "DPNODE-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        token = engine.generate_license(
            customer_id="CUST-OTHER-MACHINE",
            customer_name="Other Machine Corp",
            node_fingerprint=foreign_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 86400,
        )
        temp_license_file.write_text(token, encoding="utf-8")

        config = ServerDaemonConfig(
            host="0.0.0.0",
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config, license_engine=engine)

        with pytest.raises(LicenseEnforcementError) as exc_info:
            daemon.validate_startup_constraints()

        assert "HARDWARE_MISMATCH" in str(exc_info.value)

    def test_create_uvicorn_server_configuration(self):
        """Verify create_uvicorn_server produces a properly mapped uvicorn.Server instance."""
        config = ServerDaemonConfig(
            host="127.0.0.1",
            port=9099,
            workers=1,
            log_level="warning",
        )
        daemon = ServerDaemon(config=config)
        server = daemon.create_uvicorn_server()

        assert server.config.host == "127.0.0.1"
        assert server.config.port == 9099
        assert server.config.workers == 1
        assert server.config.log_level == "warning"

    def test_daemon_start_sets_environment_and_runs_server(
        self, temp_license_file: Path, current_fp: str, test_master_key: str
    ):
        """Verify daemon start() validates constraints, sets environment vars, and calls server.run()."""
        engine = NodeLicenseEngine(master_key=test_master_key)
        token = engine.generate_license(
            customer_id="CUST-START",
            customer_name="Start Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 86400,
        )
        temp_license_file.write_text(token, encoding="utf-8")

        config = ServerDaemonConfig(
            host="0.0.0.0",
            port=8011,
            workers=2,
            intranet_mode=True,
            license_file=str(temp_license_file),
        )
        daemon = ServerDaemon(config=config, license_engine=engine)

        mock_server = MagicMock()
        with patch.object(daemon, "create_uvicorn_server", return_value=mock_server):
            daemon.start()

            assert os.environ.get("DATAPILOT_INTRANET_MODE") == "1"
            assert os.environ.get("DATAPILOT_LICENSE_FILE") == str(temp_license_file.resolve())
            mock_server.run.assert_called_once()


class TestLicensingRESTApi:
    """Test suite for /api/licensing/* REST endpoints via FastAPI TestClient."""

    @pytest.fixture(autouse=True)
    def setup_client(self, tmp_path: Path, monkeypatch):
        test_lic_file = tmp_path / "test_api.license"
        monkeypatch.setenv("DATAPILOT_LICENSE_FILE", str(test_lic_file))
        self.license_path = test_lic_file
        self.client = TestClient(app)

    def test_get_fingerprint_endpoint(self):
        """GET /api/licensing/fingerprint returns 200 with canonical DPNODE format."""
        res = self.client.get("/api/licensing/fingerprint")
        assert res.status_code == 200
        data = res.json()
        assert "fingerprint" in data
        assert data["fingerprint"].startswith("DPNODE-")
        assert len(data["fingerprint"]) == 71

    def test_get_status_default_community(self):
        """GET /api/licensing/status with missing license file returns 200 Community defaults."""
        res = self.client.get("/api/licensing/status")
        assert res.status_code == 200
        data = res.json()
        assert data["valid"] is True
        assert data["status"] == "COMMUNITY_DEFAULT"
        assert data["tier"] == "COMMUNITY"
        assert data["max_workers"] == 1
        assert data["intranet_allowed"] is False
        assert "secret_key" not in data
        assert "master_key" not in data

    def test_install_valid_enterprise_license_endpoint(self, current_fp: str):
        """POST /api/licensing/install with valid signed token saves and activates license."""
        engine = NodeLicenseEngine()
        token = engine.generate_license(
            customer_id="CUST-REST-01",
            customer_name="REST Enterprise Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=8,
            expires_at=int(time.time()) + 86400 * 365,
            features=["intranet_daemon", "multi_client"],
        )

        install_res = self.client.post("/api/licensing/install", json={"license_token": token})
        assert install_res.status_code == 200
        install_data = install_res.json()
        assert install_data["success"] is True
        assert install_data["valid"] is True
        assert install_data["status"] == "VALID"
        assert install_data["tier"] == "ENTERPRISE_NODE"
        assert install_data["max_workers"] == 8

        # Verify status endpoint reflects updated state
        status_res = self.client.get("/api/licensing/status")
        assert status_res.status_code == 200
        status_data = status_res.json()
        assert status_data["valid"] is True
        assert status_data["tier"] == "ENTERPRISE_NODE"
        assert status_data["customer_name"] == "REST Enterprise Corp"
        assert status_data["max_workers"] == 8
        assert status_data["intranet_allowed"] is True

    def test_install_corrupted_token_returns_400(self):
        """POST /api/licensing/install with malformed token returns 400 Bad Request."""
        res = self.client.post("/api/licensing/install", json={"license_token": "corrupted_garbage_token"})
        assert res.status_code == 400
        err_data = res.json()
        assert "error" in err_data or "detail" in err_data

    def test_install_tampered_token_returns_400(self, current_fp: str):
        """POST /api/licensing/install with tampered HMAC signature returns 400 Bad Request."""
        engine = NodeLicenseEngine()
        token = engine.generate_license(
            customer_id="CUST-TAMPER-REST",
            customer_name="Tamper REST Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 86400,
        )
        tampered_token = token[:-1] + ("x" if token[-1] != "x" else "y")

        res = self.client.post("/api/licensing/install", json={"license_token": tampered_token})
        assert res.status_code == 400
        err_data = res.json()
        err_msg = str(err_data)
        assert "TAMPERED_SIGNATURE" in err_msg or "failed" in err_msg.lower()

    def test_install_empty_token_returns_400(self):
        """POST /api/licensing/install with empty string returns 400 Bad Request."""
        res = self.client.post("/api/licensing/install", json={"license_token": "   "})
        assert res.status_code == 400

    def test_install_hardware_mismatch_returns_400(self):
        """POST /api/licensing/install with token bound to foreign hardware returns 400 Bad Request."""
        engine = NodeLicenseEngine()
        foreign_fp = "DPNODE-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        token = engine.generate_license(
            customer_id="CUST-MISMATCH-REST",
            customer_name="Mismatch Corp",
            node_fingerprint=foreign_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 86400,
        )

        res = self.client.post("/api/licensing/install", json={"license_token": token})
        assert res.status_code == 400
        err_msg = str(res.json())
        assert "HARDWARE_MISMATCH" in err_msg


class TestEnterpriseCLI:
    """Test suite for Enterprise DataPilot CLI commands, options, and error exits."""

    def test_cli_fingerprint_command(self, capsys):
        """'datapilot fingerprint' returns 0 and prints canonical hardware fingerprint."""
        code = main(["fingerprint"])
        assert code == 0
        captured = capsys.readouterr()
        fp = captured.out.strip()
        assert fp.startswith("DPNODE-")
        assert len(fp) == 71

    def test_cli_license_issue_command(self, current_fp: str, capsys):
        """'datapilot license issue' returns 0 and prints signed HMAC token."""
        code = main([
            "license", "issue",
            "--customer-id", "CLI-CUST-001",
            "--customer-name", "Acme CLI Corp",
            "--fingerprint", current_fp,
            "--tier", "ENTERPRISE_NODE",
            "--workers", "6",
            "--days", "90",
            "--features", "intranet_daemon,multi_client",
        ])
        assert code == 0
        captured = capsys.readouterr()
        token = captured.out.strip()
        assert "." in token
        parts = token.split(".")
        assert len(parts) == 2

    def test_cli_license_issue_to_file(self, tmp_path: Path, current_fp: str):
        """'datapilot license issue -o <file>' writes signed token to destination file."""
        out_file = tmp_path / "saved.license"
        code = main([
            "license", "issue",
            "--customer-id", "CLI-CUST-002",
            "--customer-name", "File Output Corp",
            "--fingerprint", current_fp,
            "--tier", "ENTERPRISE_CLUSTER",
            "--workers", "16",
            "--days", "365",
            "-o", str(out_file),
        ])
        assert code == 0
        assert out_file.exists()
        token = out_file.read_text(encoding="utf-8").strip()
        assert "." in token

    def test_cli_license_verify_valid_token(self, current_fp: str, capsys):
        """'datapilot license verify --token <token>' returns 0 and prints verification table."""
        engine = NodeLicenseEngine()
        token = engine.generate_license(
            customer_id="CLI-VERIFY-01",
            customer_name="Verify Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 86400,
        )
        code = main(["license", "verify", "--token", token])
        assert code == 0
        captured = capsys.readouterr()
        assert "VERIFICATION PASSED" in captured.out
        assert "Verify Corp" in captured.out
        assert "ENTERPRISE_NODE" in captured.out

    def test_cli_license_verify_invalid_token_exits_nonzero(self, capsys):
        """'datapilot license verify --token <corrupted>' returns 1 and prints error to stderr."""
        code = main(["license", "verify", "--token", "totally_invalid_token"])
        assert code == 1
        captured = capsys.readouterr()
        assert "FAILED" in captured.err

    def test_cli_license_verify_file(self, tmp_path: Path, current_fp: str, capsys):
        """'datapilot license verify --file <path>' verifies file on disk."""
        lic_file = tmp_path / "test.license"
        engine = NodeLicenseEngine()
        token = engine.generate_license(
            customer_id="CLI-FILE-01",
            customer_name="Disk File Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=2,
            expires_at=int(time.time()) + 86400,
        )
        lic_file.write_text(token, encoding="utf-8")

        code = main(["license", "verify", "--file", str(lic_file)])
        assert code == 0
        captured = capsys.readouterr()
        assert "VERIFICATION PASSED" in captured.out

    def test_cli_license_info_command(self, tmp_path: Path, current_fp: str, capsys):
        """'datapilot license info --file <path>' prints license status summary."""
        lic_file = tmp_path / "info.license"
        engine = NodeLicenseEngine()
        token = engine.generate_license(
            customer_id="CLI-INFO-01",
            customer_name="Info Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=8,
            expires_at=int(time.time()) + 86400,
        )
        lic_file.write_text(token, encoding="utf-8")

        code = main(["license", "info", "--file", str(lic_file)])
        assert code == 0
        captured = capsys.readouterr()
        assert "ENTERPRISE_NODE" in captured.out
        assert "Max Workers: 8" in captured.out

    def test_cli_license_install_command(self, tmp_path: Path, current_fp: str, capsys):
        """'datapilot license install <token> --dest <path>' installs valid token to destination."""
        dest_file = tmp_path / "installed.license"
        engine = NodeLicenseEngine()
        token = engine.generate_license(
            customer_id="CLI-INSTALL-01",
            customer_name="Install Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 86400,
        )

        code = main(["license", "install", token, "--dest", str(dest_file)])
        assert code == 0
        assert dest_file.exists()
        assert dest_file.read_text(encoding="utf-8").strip() == token

    def test_cli_license_install_invalid_exits_nonzero(self, tmp_path: Path, capsys):
        """'datapilot license install <invalid>' returns 1 and prints rejection to stderr."""
        dest_file = tmp_path / "should_not_exist.license"
        code = main(["license", "install", "malformed_token_string", "--dest", str(dest_file)])
        assert code == 1
        assert not dest_file.exists()
        captured = capsys.readouterr()
        assert "INSTALLATION REJECTED" in captured.err

    def test_cli_serve_argument_parsing(self):
        """Verify ArgumentParser correctly parses options for 'serve' and 'server start'."""
        parser = create_cli_parser()

        args_serve = parser.parse_args([
            "serve",
            "--host", "0.0.0.0",
            "--port", "8088",
            "--workers", "4",
            "--intranet",
            "--license-file", "my.license",
            "--log-level", "debug",
        ])
        assert args_serve.command == "serve"
        assert args_serve.host == "0.0.0.0"
        assert args_serve.port == 8088
        assert args_serve.workers == 4
        assert args_serve.intranet is True
        assert args_serve.license_file == "my.license"
        assert args_serve.log_level == "debug"

        args_server = parser.parse_args([
            "server", "start",
            "--host", "127.0.0.1",
            "--port", "9000",
            "--workers", "2",
        ])
        assert args_server.command == "server"
        assert args_server.server_command == "start"
        assert args_server.host == "127.0.0.1"
        assert args_server.port == 9000
        assert args_server.workers == 2

    def test_cli_serve_intranet_rejection_without_enterprise_license(self, tmp_path: Path, capsys):
        """'datapilot serve --host 0.0.0.0' with missing enterprise license exits with status 1."""
        empty_lic = tmp_path / "empty.license"
        code = main(["serve", "--host", "0.0.0.0", "--license-file", str(empty_lic)])
        assert code == 1
        captured = capsys.readouterr()
        assert "STARTUP ERROR" in captured.err
        assert "Enterprise Node license" in captured.err

    def test_cli_server_start_alias_launches_daemon(
        self, tmp_path: Path, current_fp: str, test_master_key: str
    ):
        """'datapilot server start' correctly routes to server execution."""
        engine = NodeLicenseEngine(master_key=test_master_key)
        token = engine.generate_license(
            customer_id="CLI-SRV-ALIAS",
            customer_name="Alias Corp",
            node_fingerprint=current_fp,
            tier=LicenseTier.ENTERPRISE_NODE,
            max_workers=4,
            expires_at=int(time.time()) + 86400,
        )
        lic_file = tmp_path / "valid.license"
        lic_file.write_text(token, encoding="utf-8")

        mock_daemon = MagicMock()
        mock_daemon.validate_startup_constraints.return_value = engine.validate_license(token)

        with patch("backend.cli.ServerDaemon", return_value=mock_daemon):
            code = main([
                "server", "start",
                "--host", "0.0.0.0",
                "--license-file", str(lic_file),
                "--workers", "4",
            ])
            assert code == 0
            mock_daemon.validate_startup_constraints.assert_called_once()
            mock_daemon.start.assert_called_once()
