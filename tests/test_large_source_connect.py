import pytest
from types import SimpleNamespace

from backend.api import datasets as datasets_api
from backend.core.dataset_registry import dataset_registry


class _Store:
    def create_investigation(self, *args, **kwargs):
        return "inv"

    def record_grant(self, *args, **kwargs):
        return "grant"


def test_large_csv_connect_is_source_backed_without_loader(monkeypatch, tmp_path):
    source = tmp_path / "large.csv"
    source.write_text("id,value\n" + "\n".join(f"{i},{i * 2}" for i in range(2000)), encoding="utf-8")
    monkeypatch.setattr(datasets_api, "DEFAULT_MATERIALIZATION_POLICY", SimpleNamespace(effective_limit=lambda *a, **k: 1))
    monkeypatch.setattr(datasets_api, "_get_investigation_store", lambda: _Store())
    monkeypatch.setattr(datasets_api.dataset_loader, "load", lambda *a, **k: pytest.fail("full loader must not run"))
    entry, preview, response = datasets_api.connect_local_dataset(str(source))
    try:
        assert entry.storage_mode == "source_backed"
        assert response["streaming"] is True
        assert len(preview) <= 1000
        assert dataset_registry.get_handle(entry.dataset_id) is not None
        assert entry.dataset_id not in dataset_registry._dataframes_cache
    finally:
        dataset_registry.remove(entry.dataset_id)


def test_oversized_json_fails_before_loader(monkeypatch, tmp_path):
    source = tmp_path / "large.json"
    source.write_text('[{"id": 1}]', encoding="utf-8")
    monkeypatch.setattr(datasets_api, "DEFAULT_MATERIALIZATION_POLICY", SimpleNamespace(effective_limit=lambda *a, **k: 1))
    monkeypatch.setattr(datasets_api.dataset_loader, "load", lambda *a, **k: pytest.fail("full loader must not run"))
    with pytest.raises(datasets_api.HTTPException) as exc:
        datasets_api.connect_local_dataset(str(source))
    assert exc.value.status_code == 413
    assert exc.value.detail["error_code"] == "SOURCE_NATIVE_CONVERSION_REQUIRED"


def test_oversized_excel_fails_before_loader(monkeypatch, tmp_path):
    from openpyxl import Workbook

    source = tmp_path / "large.xlsx"
    workbook = Workbook(write_only=True)
    worksheet = workbook.create_sheet("Data")
    worksheet.append(["id", "value"])
    worksheet.append([1, 2])
    workbook.save(source)
    monkeypatch.setattr(datasets_api, "DEFAULT_MATERIALIZATION_POLICY", SimpleNamespace(effective_limit=lambda *a, **k: 1))
    monkeypatch.setattr(datasets_api.dataset_loader, "load", lambda *a, **k: pytest.fail("full loader must not run"))
    with pytest.raises(datasets_api.HTTPException) as exc:
        datasets_api.connect_local_dataset(str(source))
    assert exc.value.status_code == 413
    assert exc.value.detail["error_code"] == "SOURCE_NATIVE_CONVERSION_REQUIRED"
