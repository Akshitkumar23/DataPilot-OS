import pandas as pd
import pytest

from backend.core.dataset_access import MaterializationBudgetExceeded
from backend.core.dataset_handle import DatasetHandle, source_fingerprint
from backend.core.dataset_registry import DatasetEntry, dataset_registry


def _entry(path, dataset_id="budgeted"):
    return DatasetEntry(
        dataset_id=dataset_id,
        name=path.name,
        file_path=str(path),
        format="CSV",
        row_count=2,
        column_count=1,
        knowledge_model={"columns": ["x"]},
        loaded_at="now",
        file_hash=source_fingerprint(str(path)),
        storage_mode="source_backed",
        estimated_materialized_bytes=10_000,
    )


def test_acquire_rejects_before_pandas_reader(monkeypatch, tmp_path):
    source = tmp_path / "large.csv"
    source.write_text("x\n1\n2\n", encoding="utf-8")
    entry = _entry(source)
    handle = DatasetHandle(entry.dataset_id, str(source), "csv", entry.file_hash, estimated_materialized_bytes=10_000)
    dataset_registry.register(entry.dataset_id, entry)
    dataset_registry.register_handle(handle)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: pytest.fail("reader must not be called"))
    with pytest.raises(MaterializationBudgetExceeded) as exc:
        dataset_registry.acquire_dataframe(entry.dataset_id, reason="training", max_bytes=100)
    assert "source-native" in str(exc.value)
    dataset_registry.remove(entry.dataset_id)


def test_small_cached_dataframe_remains_compatible(tmp_path):
    source = tmp_path / "small.csv"
    source.write_text("x\n1\n", encoding="utf-8")
    entry = _entry(source, "small")
    frame = pd.DataFrame({"x": [1]})
    dataset_registry.register("small", entry)
    dataset_registry.register("small", frame)
    assert dataset_registry.get_dataframe("small") is frame
    dataset_registry.remove("small")

