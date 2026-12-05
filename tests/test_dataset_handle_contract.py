from dataclasses import FrozenInstanceError

import pytest

from backend.core.dataset_handle import DatasetHandle, source_fingerprint


def test_handle_is_immutable_and_detects_source_drift(tmp_path):
    source = tmp_path / "orders.csv"
    source.write_text("id,total\n1,10\n", encoding="utf-8")
    handle = DatasetHandle(
        dataset_id="orders",
        source_path=str(source),
        format="CSV",
        fingerprint=source_fingerprint(str(source)),
        schema=(("id", "BIGINT"), ("total", "BIGINT")),
        row_count=1,
        estimated_materialized_bytes=128,
    )
    assert handle.validate_source()
    with pytest.raises(FrozenInstanceError):
        handle.storage_mode = "materialized"
    source.write_text("id,total\n1,10\n2,20\n", encoding="utf-8")
    assert not handle.validate_source()


def test_derived_handle_increments_version(tmp_path):
    parent = tmp_path / "parent.csv"
    child = tmp_path / "child.parquet"
    parent.write_text("id\n1\n", encoding="utf-8")
    child.write_bytes(b"PAR1placeholderPAR1")
    handle = DatasetHandle("d", str(parent), "csv", source_fingerprint(str(parent)))
    derived = handle.derived(source_path=str(child), fingerprint=source_fingerprint(str(child)), format="parquet")
    assert derived.storage_mode == "derived"
    assert derived.mutation_version == 1
    assert derived.provenance["parent_fingerprint"] == handle.fingerprint

