"""Adversarial tests for git-worktree isolation of subagent workers."""

from __future__ import annotations

import os
import subprocess

import pytest

from backend.agent.subagent_runner import (
    SubagentTaskSpec,
    _WorktreeError,
    _apply_worktree_patch,
    _create_worker_worktree,
    _remove_worktree,
    _worktree_patch,
    subagent_runner,
)

pytestmark = pytest.mark.skipif(subprocess.run(["git", "--version"], capture_output=True).returncode != 0, reason="git required")


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)


def _init_repo(path):
    assert _git(path, "init", "-q").returncode == 0
    _git(path, "config", "user.email", "tests@datapilot.local")
    _git(path, "config", "user.name", "DataPilot Tests")
    _git(path, "config", "commit.gpgsign", "false")
    (path / "app.py").write_text("value = 1\n", encoding="utf-8")
    assert _git(path, "add", "-A").returncode == 0
    assert _git(path, "commit", "-q", "-m", "baseline").returncode == 0


def test_worktree_is_created_and_cleaned(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    info = _create_worker_worktree(str(repo), "worker_1")
    try:
        assert os.path.isdir(os.path.join(info["path"], ".git")) or os.path.isfile(os.path.join(info["path"], ".git"))
        assert os.path.isfile(os.path.join(info["workspace"], "app.py"))
        listed = _git(repo, "worktree", "list")
        assert info["path"].replace("\\", "/").lower() in listed.stdout.replace("\\", "/").lower()
    finally:
        _remove_worktree(info)

    listed_after = _git(repo, "worktree", "list")
    assert info["path"].replace("\\", "/").lower() not in listed_after.stdout.replace("\\", "/").lower()


def test_isolated_changes_merge_back_cleanly(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    info = _create_worker_worktree(str(repo), "worker_1")
    try:
        (repo / "app.py")  # untouched main checkout
        with open(os.path.join(info["workspace"], "app.py"), "w", encoding="utf-8") as fh:
            fh.write("value = 2\n")
        with open(os.path.join(info["workspace"], "fresh.py"), "w", encoding="utf-8") as fh:
            fh.write("print('new file')\n")

        patch = _worktree_patch(info)
        applied, detail = _apply_worktree_patch(info, patch)
        assert applied is True, detail
        assert (repo / "app.py").read_text(encoding="utf-8") == "value = 2\n"
        assert (repo / "fresh.py").read_text(encoding="utf-8") == "print('new file')\n"
    finally:
        _remove_worktree(info)


def test_conflicting_main_checkout_edit_fails_closed(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    info = _create_worker_worktree(str(repo), "worker_1")
    try:
        with open(os.path.join(info["workspace"], "app.py"), "w", encoding="utf-8") as fh:
            fh.write("value = 100\n")
        (repo / "app.py").write_text("value = 999\n", encoding="utf-8")  # concurrent user edit

        patch = _worktree_patch(info)
        applied, detail = _apply_worktree_patch(info, patch)
        assert applied is False
        assert detail
        assert (repo / "app.py").read_text(encoding="utf-8") == "value = 999\n"
    finally:
        _remove_worktree(info)


def test_non_repo_workspace_is_rejected_loudly(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(_WorktreeError) as err:
        _create_worker_worktree(str(plain), "worker_1")
    assert err.value.code == "WORKTREE_NOT_A_REPO"


def test_spec_isolation_field_validation_and_alias():
    spec = SubagentTaskSpec(objective="do work", worker_isolation="worktree")
    assert spec.isolation == "worktree"
    assert SubagentTaskSpec(objective="do work").isolation == "inherit"
    with pytest.raises(Exception):
        SubagentTaskSpec(objective="do work", isolation="container")


def test_run_parallel_rejects_worktree_on_non_repo_before_dispatch(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    result = subagent_runner.run_parallel(
        [{"objective": "mutate something", "allow_mutations": True, "isolation": "worktree"}],
        parent_mode="act",
        workspace_path=str(plain),
    )
    assert result["ok"] is False
    assert result["error_code"] == "WORKTREE_NOT_A_REPO"
    assert result["workers"] == []
