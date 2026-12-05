import inspect
from pathlib import Path

from backend.agent import copilot_tools, tools
from backend.agent.permissions import AgentPolicy, workspace_registry


def test_create_patch_move_emit_durable_effect_ids(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    created = tools.create_file(str(tmp_path / "a.txt"), "one", task_id="run-a")
    assert created.success and created.metadata["effect_id"]
    patched = tools.apply_file_patch(str(tmp_path / "a.txt"), "two", task_id="run-a")
    assert patched.success and patched.metadata["effect_id"]
    moved = tools.move_file(str(tmp_path / "a.txt"), str(tmp_path / "b.txt"), task_id="run-a")
    assert moved.success and moved.metadata["effect_id"]


def test_copilot_has_no_ram_checkpoint_bypass():
    source = inspect.getsource(copilot_tools)
    assert "workspace_checkpoints" not in source
    assert "_capture_checkpoint_before_mutation" not in source


def test_mutation_functions_route_through_file_effect_coordinator():
    for function in (tools.create_file, tools.apply_file_patch, tools.edit_file, tools.move_file):
        source = inspect.getsource(function)
        assert "coordinator.prepare" in source
        assert "coordinator.commit" in source


def test_command_cancellation_never_spawns_pid_only_taskkill():
    module_source = inspect.getsource(tools)
    assert "subprocess.run(" not in module_source
    assert "subprocess" not in inspect.getsource(tools._kill_process_tree)

    class Owned:
        def __init__(self):
            self.terminated = False

        def terminate_tree(self):
            self.terminated = True

    owned = Owned()
    tools._ACTIVE_PROCESSES["owned-cancel"] = owned
    try:
        assert tools.cancel_running_command("owned-cancel") is True
        assert owned.terminated is True
        assert tools._kill_process_tree(12345) is False
    finally:
        tools._ACTIVE_PROCESSES.pop("owned-cancel", None)
