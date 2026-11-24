import os
import time
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from backend.dataset_engine.loader import dataset_loader
from backend.core.dataset_registry import dataset_registry, DatasetEntry
from backend.core.source_execution_planner import source_execution_planner
from backend.sql_engine.duckdb_manager import GovernedDuckDBManager
from backend.ds_engine.dataset_profiler import DatasetProfiler
from backend.api.datasets import select_excel_sheet, SelectSheetRequest


@pytest.fixture(autouse=True)
def clean_registry():
    dataset_registry.clear()


@pytest.fixture
def temp_workspace(tmp_path):
    """Provides disposable files with various formats, encodings, and delimiters."""
    # 1. Standard CSV
    csv_file = tmp_path / "standard.csv"
    csv_file.write_text("id,val,category\n1,10.5,A\n2,20.0,B\n3,35.2,A\n", encoding="utf-8")

    # 2. Semicolon delimited CSV
    semi_csv = tmp_path / "semicolon.csv"
    semi_csv.write_text("id;metric;status\n100;42.5;Active\n200;99.9;Inactive\n", encoding="utf-8")

    # 3. Tab delimited TSV
    tsv_file = tmp_path / "tab_separated.tsv"
    tsv_file.write_text("code\tscore\tlabel\nX1\t9.8\tPositive\nX2\t4.1\tNegative\n", encoding="utf-8")

    # 4. Multi-sheet Excel workbook
    excel_file = tmp_path / "multi_sheet.xlsx"
    with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
        pd.DataFrame({"metric": [1, 2, 3], "revenue": [100, 200, 300]}).to_excel(writer, sheet_name="Financials", index=False)
        pd.DataFrame({"emp_id": [10, 20], "dept": ["HR", "Eng"]}).to_excel(writer, sheet_name="Headcount", index=False)
        # Empty sheet with headers only
        pd.DataFrame(columns=["col_a", "col_b"]).to_excel(writer, sheet_name="EmptyHeaders", index=False)

    return {
        "csv": str(csv_file),
        "semi_csv": str(semi_csv),
        "tsv": str(tsv_file),
        "excel": str(excel_file),
        "tmp_dir": tmp_path,
    }


def make_entry(dataset_id: str, name: str, file_path: str, df: pd.DataFrame, format: str = "csv", **kwargs) -> DatasetEntry:
    """Helper to build a valid DatasetEntry for tests."""
    return DatasetEntry(
        dataset_id=dataset_id,
        name=name,
        file_path=file_path,
        format=format,
        row_count=len(df),
        column_count=len(df.columns),
        knowledge_model={"columns": list(df.columns)},
        loaded_at="2026-10-10T00:00:00",
        file_hash="test_hash",
        initial_df_hash=DatasetProfiler.compute_hash(df),
        is_mutated=kwargs.get("is_mutated", False),
        source_file_mtime=os.path.getmtime(file_path) if os.path.exists(file_path) else None,
        source_file_size=os.path.getsize(file_path) if os.path.exists(file_path) else None,
        sheet_name=kwargs.get("sheet_name"),
        available_sheets=kwargs.get("available_sheets") or [],
        is_source_native=kwargs.get("is_source_native", True),
        source_storage=kwargs.get("source_storage", "source_native")
    )


def test_excel_sheet_discovery(temp_workspace):
    """Verify get_excel_sheets discovers all sheets without reading full data."""
    sheets = dataset_loader.get_excel_sheets(temp_workspace["excel"])
    assert sheets == ["Financials", "Headcount", "EmptyHeaders"]


def test_excel_sheet_loading_and_switching(temp_workspace):
    """Verify reading specific sheets from Excel and switching sheets via select_excel_sheet API."""
    excel_path = temp_workspace["excel"]
    df_fin, res_fin = dataset_loader.load(excel_path, sheet_name="Financials")
    assert res_fin.success is True
    assert list(df_fin.columns) == ["metric", "revenue"]
    assert len(df_fin) == 3

    dataset_id = "ds_excel_test"
    entry = make_entry(
        dataset_id=dataset_id,
        name="multi_sheet.xlsx",
        file_path=excel_path,
        df=df_fin,
        format="xlsx",
        sheet_name="Financials",
        available_sheets=["Financials", "Headcount", "EmptyHeaders"]
    )
    dataset_registry.register(dataset_id, entry)
    dataset_registry.register(dataset_id, df_fin)
    dataset_registry.set_active(dataset_id)

    # Call select_excel_sheet API to switch to Headcount
    resp = select_excel_sheet(dataset_id, SelectSheetRequest(sheet_name="Headcount"))
    assert resp["sheet_name"] == "Headcount"
    assert resp["row_count"] == 2

    # Verify registry state is updated
    active_entry = dataset_registry.get(dataset_id)
    assert active_entry.sheet_name == "Headcount"
    switched_df = dataset_registry.get_dataframe(dataset_id)
    assert list(switched_df.columns) == ["emp_id", "dept"]
    assert len(switched_df) == 2


def test_excel_empty_sheet_handling(temp_workspace):
    """Verify loading empty sheet produces empty DataFrame with preserved columns."""
    df_empty, res_empty = dataset_loader.load(temp_workspace["excel"], sheet_name="EmptyHeaders")
    assert res_empty.success is True
    assert len(df_empty) == 0
    assert list(df_empty.columns) == ["col_a", "col_b"]


def test_csv_delimiter_sniffing(temp_workspace):
    """Verify dataset_loader auto-detects semicolon and tab delimiters."""
    df_semi, res_semi = dataset_loader.load(temp_workspace["semi_csv"])
    assert res_semi.success is True
    assert list(df_semi.columns) == ["id", "metric", "status"]
    assert len(df_semi) == 2

    df_tsv, res_tsv = dataset_loader.load(temp_workspace["tsv"])
    assert res_tsv.success is True
    assert list(df_tsv.columns) == ["code", "score", "label"]
    assert len(df_tsv) == 2


def test_source_execution_planner_csv_vs_excel(temp_workspace):
    """Verify planner routes CSV to direct_file_scan and Excel to in_memory_dataframe."""
    # 1. Unmodified CSV -> direct_file_scan
    csv_path = temp_workspace["csv"]
    df_csv, res_csv = dataset_loader.load(csv_path)
    csv_entry = make_entry("ds_csv", "standard.csv", csv_path, df_csv, format="csv")
    dataset_registry.register("ds_csv", csv_entry)
    dataset_registry.register("ds_csv", df_csv)

    plan_csv = source_execution_planner.plan_sql(dataset_entry=csv_entry, df=df_csv, sql="SELECT * FROM dataset")
    assert plan_csv.mode == "direct_file_scan"
    assert plan_csv.pushdown_supported is True

    # 2. Excel -> in_memory_dataframe
    xl_path = temp_workspace["excel"]
    df_xl, res_xl = dataset_loader.load(xl_path, sheet_name="Financials")
    xl_entry = make_entry("ds_xl", "multi_sheet.xlsx", xl_path, df_xl, format="xlsx", sheet_name="Financials")
    dataset_registry.register("ds_xl", xl_entry)
    dataset_registry.register("ds_xl", df_xl)

    plan_xl = source_execution_planner.plan_sql(dataset_entry=xl_entry, df=df_xl, sql="SELECT * FROM dataset")
    assert plan_xl.mode == "in_memory_dataframe"
    assert plan_xl.pushdown_supported is False


def test_in_memory_mutation_prevents_direct_scan(temp_workspace):
    """Verify that any in-memory cleaning or mutation falls back to in_memory_dataframe."""
    csv_path = temp_workspace["csv"]
    df_csv, _ = dataset_loader.load(csv_path)
    dataset_id = "ds_mut"
    entry = make_entry(dataset_id, "standard.csv", csv_path, df_csv, format="csv")
    dataset_registry.register(dataset_id, entry)
    dataset_registry.register(dataset_id, df_csv)

    # Initially direct scan
    initial_plan = source_execution_planner.plan_sql(dataset_entry=entry, df=df_csv, sql="SELECT COUNT(*) FROM dataset")
    assert initial_plan.mode == "direct_file_scan"

    # Simulate cleaning mutation
    mutated_df = df_csv.copy()
    mutated_df["val"] = mutated_df["val"] * 2
    dataset_registry.update_dataframe(dataset_id, mutated_df)

    updated_entry = dataset_registry.get(dataset_id)
    assert updated_entry.is_mutated is True

    # Mutated dataset must NEVER be directly scanned from original file
    post_mutation_plan = source_execution_planner.plan_sql(dataset_entry=updated_entry, df=mutated_df, sql="SELECT COUNT(*) FROM dataset")
    assert post_mutation_plan.mode == "in_memory_dataframe"
    assert post_mutation_plan.pushdown_supported is False
    assert "modified in memory" in post_mutation_plan.reason.lower()


def test_drift_detection_on_external_modification(temp_workspace):
    """Verify that external changes to the file trigger drift detection and prevent stale direct scans."""
    file_path = temp_workspace["csv"]
    df_csv, _ = dataset_loader.load(file_path)
    dataset_id = "ds_drift"
    entry = make_entry(dataset_id, "standard.csv", file_path, df_csv, format="csv")
    dataset_registry.register(dataset_id, entry)
    dataset_registry.register(dataset_id, df_csv)

    # Initial check
    has_drift = entry.check_drift()
    assert has_drift is False
    assert entry.drift_detected is False

    # Wait 50ms and append data to the file on disk
    time.sleep(0.05)
    with open(file_path, "a", encoding="utf-8") as f:
        f.write("4,99.9,B\n")

    has_drift_after = entry.check_drift()
    assert has_drift_after is True
    assert entry.drift_detected is True

    # Planner must reject direct scan on drifted file
    drifted_plan = source_execution_planner.plan_sql(dataset_entry=entry, df=df_csv, sql="SELECT * FROM dataset")
    assert drifted_plan.mode == "in_memory_dataframe"
    assert "drifted on disk" in drifted_plan.reason.lower()


def test_duckdb_execution_and_oracle_parity(temp_workspace):
    """Verify DuckDB execution result matches pandas Oracle exactly."""
    file_path = temp_workspace["csv"]
    df_csv, _ = dataset_loader.load(file_path)
    dataset_id = "ds_oracle"

    sql = "SELECT category, SUM(val) as total_val FROM dataset GROUP BY category ORDER BY category"
    res = GovernedDuckDBManager.execute_query(
        sql=sql,
        df=df_csv,
        dataset_id=dataset_id,
        source_file_path=file_path
    )

    assert res.status == "SUCCEEDED"
    assert res.execution_mode == "direct_file_scan"
    assert res.pushdown_supported is True

    # Oracle comparison with Pandas
    oracle_df = df_csv.groupby("category")["val"].sum().reset_index().rename(columns={"val": "total_val"}).sort_values("category")
    duck_rows = res.rows
    assert len(duck_rows) == len(oracle_df)
    for duck_row, (_, oracle_row) in zip(duck_rows, oracle_df.iterrows()):
        assert duck_row["category"] == oracle_row["category"]
        assert pytest.approx(duck_row["total_val"]) == oracle_row["total_val"]


def test_save_result_dataset_metadata():
    """Regression test: verify saved analytical results are registered with is_source_native=False and source_storage=managed_upload."""
    from backend.api.datasets import save_result_as_dataset, SaveAsDatasetRequest

    save_req = SaveAsDatasetRequest(
        name="regression_test_saved_table",
        columns=["dim_a", "metric_b"],
        rows=[{"dim_a": "alpha", "metric_b": 100}, {"dim_a": "beta", "metric_b": 200}],
        parent_dataset_id="ds_parent_123"
    )
    resp = save_result_as_dataset(save_req)
    saved_id = resp["dataset_id"]
    entry = dataset_registry.get(saved_id)
    assert entry is not None
    assert entry.is_source_native is False
    assert entry.source_storage == "managed_upload"


def test_utf16_le_and_be_csv_tsv_loading(tmp_path):
    """Verify UTF-16 LE and UTF-16 BE files (with and without BOM) load without null-byte false positives."""
    raw_csv = "id,name,amount\n101,Alpha,120.5\n102,Beta,340.0\n103,Gamma,99.9\n"
    raw_tsv = "code\tdept\tsalary\nX1\tEng\t150000\nX2\tSales\t120000\n"

    # 1. UTF-16 LE with BOM
    f_utf16_le_bom = tmp_path / "data_utf16_le_bom.csv"
    f_utf16_le_bom.write_bytes(raw_csv.encode("utf-16"))
    df_le_bom, res_le_bom = dataset_loader.load(str(f_utf16_le_bom))
    assert res_le_bom.success is True
    assert len(df_le_bom) == 3
    assert list(df_le_bom.columns) == ["id", "name", "amount"]
    assert "utf-16" in res_le_bom.encoding.lower()

    # 2. UTF-16 LE without BOM
    f_utf16_le_nobom = tmp_path / "data_utf16_le_nobom.csv"
    f_utf16_le_nobom.write_bytes(raw_csv.encode("utf-16-le"))
    df_le_nobom, res_le_nobom = dataset_loader.load(str(f_utf16_le_nobom))
    assert res_le_nobom.success is True
    assert len(df_le_nobom) == 3
    assert list(df_le_nobom.columns) == ["id", "name", "amount"]

    # 3. UTF-16 BE with BOM
    f_utf16_be_bom = tmp_path / "data_utf16_be_bom.csv"
    f_utf16_be_bom.write_bytes(b"\xfe\xff" + raw_csv.encode("utf-16-be"))
    df_be_bom, res_be_bom = dataset_loader.load(str(f_utf16_be_bom))
    assert res_be_bom.success is True
    assert len(df_be_bom) == 3
    assert list(df_be_bom.columns) == ["id", "name", "amount"]

    # 4. UTF-16 BE without BOM
    f_utf16_be_nobom = tmp_path / "data_utf16_be_nobom.csv"
    f_utf16_be_nobom.write_bytes(raw_csv.encode("utf-16-be"))
    df_be_nobom, res_be_nobom = dataset_loader.load(str(f_utf16_be_nobom))
    assert res_be_nobom.success is True
    assert len(df_be_nobom) == 3
    assert list(df_be_nobom.columns) == ["id", "name", "amount"]

    # 5. UTF-16 TSV with delimiter sniffing
    f_utf16_tsv = tmp_path / "data_utf16.tsv"
    f_utf16_tsv.write_bytes(raw_tsv.encode("utf-16"))
    df_tsv, res_tsv = dataset_loader.load(str(f_utf16_tsv))
    assert res_tsv.success is True
    assert len(df_tsv) == 2
    assert list(df_tsv.columns) == ["code", "dept", "salary"]


def test_content_aware_magic_byte_extension_mismatch(tmp_path):
    """Verify magic byte detection correctly classifies files despite mismatched extensions."""
    # 1. Parquet file disguised as .csv
    pq_as_csv = tmp_path / "disguised_parquet.csv"
    df_sample = pd.DataFrame({"sku": ["A1", "B2"], "qty": [10, 20]})
    df_sample.to_parquet(pq_as_csv)

    fmt = dataset_loader.detect_format(str(pq_as_csv))
    assert fmt == "PARQUET"
    df_loaded, res = dataset_loader.load(str(pq_as_csv))
    assert res.success is True
    assert res.format == "PARQUET"
    assert len(df_loaded) == 2
    assert any("mismatch" in w.lower() for w in res.warnings)

    # 2. SQLite database disguised as .csv
    import sqlite3
    sqlite_as_csv = tmp_path / "disguised_sqlite.csv"
    conn = sqlite3.connect(sqlite_as_csv)
    conn.execute("CREATE TABLE metrics (metric_name TEXT, val REAL)")
    conn.execute("INSERT INTO metrics VALUES ('cpu', 45.2), ('mem', 78.1)")
    conn.commit()
    conn.close()

    fmt_sql = dataset_loader.detect_format(str(sqlite_as_csv))
    assert fmt_sql == "SQLITE"
    df_sql, res_sql = dataset_loader.load(str(sqlite_as_csv))
    assert res_sql.success is True
    assert res_sql.format == "SQLITE"
    assert len(df_sql) == 2


def test_unsupported_format_and_binary_rejection(tmp_path):
    """Verify unknown binary files and executables are rejected with explicit UNSUPPORTED_FORMAT errors."""
    # 1. Windows PE Executable named .csv (MZ header)
    exe_as_csv = tmp_path / "trojan.csv"
    exe_as_csv.write_bytes(b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00" + b"\x00" * 64)

    with pytest.raises(ValueError, match="UNSUPPORTED_FORMAT"):
        dataset_loader.detect_format(str(exe_as_csv))

    df, res = dataset_loader.load(str(exe_as_csv))
    assert df is None
    assert res.success is False
    assert "UNSUPPORTED_FORMAT" in res.error

    # 2. PDF file named .csv (%PDF header)
    pdf_as_csv = tmp_path / "invoice.csv"
    pdf_as_csv.write_bytes(b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n")

    with pytest.raises(ValueError, match="UNSUPPORTED_FORMAT"):
        dataset_loader.detect_format(str(pdf_as_csv))

    df_pdf, res_pdf = dataset_loader.load(str(pdf_as_csv))
    assert df_pdf is None
    assert res_pdf.success is False
    assert "UNSUPPORTED_FORMAT" in res_pdf.error

    # 3. File with unsupported extension (.exe, .pdf, .bin)
    unknown_file = tmp_path / "application.exe"
    unknown_file.write_bytes(b"MZ" + b"\x00" * 32)
    with pytest.raises(ValueError, match="UNSUPPORTED_FORMAT"):
        dataset_loader.detect_format(str(unknown_file))
