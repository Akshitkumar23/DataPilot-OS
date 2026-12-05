from datetime import datetime, timezone

import pandas as pd
import numpy as np
import pytest

from backend.agent import copilot_tools
from backend.agent.copilot_tools import CopilotToolContext, copilot_tool_catalog
from backend.agent.subagent_runner import _clone_dataframe_for_worker
from backend.core.dataset_access import MaterializationBudgetExceeded
from backend.core.dataset_handle import DatasetHandle, source_fingerprint
from backend.core.dataset_registry import DatasetEntry, dataset_registry


@pytest.fixture()
def source_backed_dataset(tmp_path):
    path = tmp_path / "large.csv"
    path.write_text("region,sales\nNorth,10\nSouth,20\nNorth,15\n", encoding="utf-8")
    dataset_id = "ds_source_integration"
    entry = DatasetEntry(
        dataset_id=dataset_id,
        name=path.name,
        file_path=str(path),
        format="CSV",
        row_count=3,
        column_count=2,
        knowledge_model={"columns": ["region", "sales"]},
        loaded_at=datetime.now(timezone.utc).isoformat(),
        file_hash=source_fingerprint(str(path)),
        source_file_mtime=path.stat().st_mtime,
        source_file_size=path.stat().st_size,
        storage_mode="source_backed",
        estimated_materialized_bytes=10**12,
        streaming_capabilities=["preview", "profile", "project", "filter", "aggregate"],
    )
    handle = DatasetHandle(
        dataset_id=dataset_id,
        source_path=str(path),
        format="csv",
        fingerprint=entry.file_hash,
        schema=(("region", "VARCHAR"), ("sales", "BIGINT")),
        row_count=3,
        estimated_materialized_bytes=10**12,
    )
    dataset_registry.register(dataset_id, entry)
    dataset_registry.register_handle(handle)
    dataset_registry.set_active(dataset_id)
    try:
        yield dataset_id
    finally:
        dataset_registry.remove(dataset_id)


def test_profile_and_aggregate_do_not_materialize_source(source_backed_dataset, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("source-backed Copilot tool attempted full materialization")

    monkeypatch.setattr(dataset_registry, "get_dataframe", forbidden)
    profile, _ = copilot_tools._handle_profile_dataset(
        {"dataset_id": source_backed_dataset}, {"dataset_id": source_backed_dataset}
    )
    aggregate, _ = copilot_tools._handle_aggregate_or_group(
        {"group_by": ["region"], "metric": "sales", "aggregation": "sum"},
        {"dataset_id": source_backed_dataset},
    )
    filtered, _ = copilot_tools._handle_filter_and_sort(
        {"column": "sales", "operator": ">", "value": 10, "sort_by": "sales", "order": "desc", "limit": 10},
        {"dataset_id": source_backed_dataset},
    )

    assert profile["ok"] is True
    assert profile["storage_mode"] == "source_backed"
    assert aggregate["ok"] is True
    assert aggregate["storage_mode"] == "source_backed"
    assert sorted(row["sales_sum"] for row in aggregate["sample_rows"]) == [20, 25]
    assert filtered["ok"] is True
    assert [row["sales"] for row in filtered["sample_rows"]] == [20, 15]


def test_pandas_only_acquisition_fails_before_reader(source_backed_dataset, monkeypatch):
    monkeypatch.setattr(pd, "read_csv", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("reader called")))
    with pytest.raises(MaterializationBudgetExceeded, match="MATERIALIZATION_APPROVAL_REQUIRED"):
        dataset_registry.acquire_dataframe(
            source_backed_dataset,
            reason="pandas-only model training",
            max_bytes=1024,
            mutable=True,
        )


def test_pandas_only_copilot_tool_is_rejected_before_execution(source_backed_dataset):
    ctx = CopilotToolContext(
        dataset_id=source_backed_dataset,
        dataset_storage_mode="source_backed",
        df=pd.DataFrame({"region": ["preview"], "sales": [1]}),
    )
    result = copilot_tool_catalog.execute("diagnose_missingness", {}, ctx)

    assert result["ok"] is False
    assert result["error_code"] == "MATERIALIZATION_APPROVAL_REQUIRED"


def test_source_mutation_creates_verified_derived_version(source_backed_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_DERIVED_DATA_DIR", str(tmp_path / "derived"))
    updated = pd.DataFrame({"region": ["North"], "sales": [99]})

    assert dataset_registry.update_dataframe(source_backed_dataset, updated) is True
    handle = dataset_registry.get_handle(source_backed_dataset)
    entry = dataset_registry.get(source_backed_dataset)

    assert handle is not None and handle.storage_mode == "derived"
    assert handle.mutation_version == 1
    assert handle.validate_source() is True
    assert entry is not None and entry.storage_mode == "derived"


def test_read_only_subagent_clone_is_shallow_but_mutation_isolated():
    frame = pd.DataFrame({"x": [1, 2, 3]})
    read_only = _clone_dataframe_for_worker(frame, mutating=False)
    mutating = _clone_dataframe_for_worker(frame, mutating=True)

    assert read_only is not frame
    assert np.shares_memory(read_only["x"].to_numpy(), frame["x"].to_numpy())
    mutating.loc[0, "x"] = 99
    assert frame.loc[0, "x"] == 1
