import os
import sys

import pytest

from backend.agent.command_broker import command_broker
from backend.agent.command_manifest import CommandManifest, CommandManifestError
from backend.agent.windows_sandbox import SandboxUnavailableError


def _manifest(tmp_path, **overrides):
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT") if key in os.environ}
    values = dict(
        executable=sys.executable,
        argv=(sys.executable, "-c", "print('broker-ok')"),
        cwd=str(tmp_path),
        read_paths=(str(tmp_path),),
        env=env,
    )
    values.update(overrides)
    return CommandManifest.create(**values)


def test_broker_never_silently_falls_back(tmp_path):
    with pytest.raises(SandboxUnavailableError, match="explicit reduced-isolation approval"):
        command_broker.run(_manifest(tmp_path), allow_reduced_isolation=False)


def test_approved_reduced_mode_is_truthfully_reported(tmp_path):
    result = command_broker.run(_manifest(tmp_path), allow_reduced_isolation=True)
    assert result.ok is True
    assert result.stdout.strip() == "broker-ok"
    assert result.isolation_mode == "reduced_isolation"
    assert result.job_enforced is True
    assert "low integrity" in (result.warning or "").lower()


def test_manifest_rejects_secret_environment(tmp_path):
    with pytest.raises(CommandManifestError, match="non-allowlisted"):
        _manifest(tmp_path, env={"API_KEY": "secret"})


def test_manifest_rejects_unbrokered_domain_allowlist(tmp_path):
    with pytest.raises(CommandManifestError, match="network is disabled"):
        _manifest(tmp_path, allowed_domains=("example.com",))
