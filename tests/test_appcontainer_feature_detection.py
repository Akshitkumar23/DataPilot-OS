import sys

import pytest

from backend.agent.command_manifest import CommandManifest
from backend.agent.windows_native import appcontainer_api_available
from backend.agent.windows_sandbox import SandboxUnavailableError, WindowsSandboxRunner


def test_feature_detection_is_boolean_and_never_claims_adapter():
    assert isinstance(appcontainer_api_available(), bool)


def test_non_windows_never_simulates_windows_isolation(monkeypatch, tmp_path):
    runner = WindowsSandboxRunner()
    monkeypatch.setattr("backend.agent.windows_sandbox.sys.platform", "linux")
    monkeypatch.setattr(runner, "appcontainer_available", lambda: False)
    manifest = object.__new__(CommandManifest)
    monkeypatch.setattr(CommandManifest, "validate", lambda _self: None)
    with pytest.raises(SandboxUnavailableError, match="unavailable on this platform"):
        runner.launch(manifest, allow_reduced_isolation=True)


def test_export_without_bound_adapter_still_fails_closed(monkeypatch):
    runner = WindowsSandboxRunner()
    monkeypatch.setattr(runner, "appcontainer_available", lambda: True)
    manifest = object.__new__(CommandManifest)
    monkeypatch.setattr(CommandManifest, "validate", lambda _self: None)
    with pytest.raises(SandboxUnavailableError, match="policy-bound launch is unavailable"):
        runner.launch(manifest, allow_reduced_isolation=False)

