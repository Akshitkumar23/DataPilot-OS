"""
DataPilot OS — Unit & Adversarial Test Suite: Customer Folder Batch Reconciler.
Pillar 6: Mixed-Format Ingestion, Schema Reconciliation, & Cross-File Sequential Drift Engine.

Verifies:
1. Multi-format directory scanning (CSV, TSV, Excel, Parquet) with nested folders.
2. Chronological period inference across ISO, Month-Year, Quarter, and Fiscal formats.
3. Cryptographic SHA-256 fingerprinting.
4. Robust synonym clustering and Levenshtein header matching.
5. Cross-file type divergence resolution to safe supertypes.
6. Master dataset consolidation with provenance tagging and typed null padding.
7. Sequential volume anomaly detection (spikes and drops).
8. Bessel-corrected ($ddof=1$) metric drift detection.
9. Missing chronological period detection across months, quarters, and fiscal periods.
10. Tukey fence outlier transaction identification.
11. Schema evolution tracking across sequential periods.
12. Adversarial cases: empty directories, non-existent paths, non-data files, corrupted data.
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Generator

import numpy as np
import pandas as pd
import pytest

from backend.workflows.folder_reconciler import (
    BUSINESS_SYNONYM_CLUSTERS,
    ColumnSynonymMapping,
    ConsolidatedDatasetBuilder,
    CrossFileDriftDetector,
    CustomerFolderReconciler,
    DiscoveredFile,
    DriftAnalysisResult,
    FileIngestResult,
    FolderScanner,
    MultiFormatFileLoader,
    SchemaAlignmentEngine,
    SchemaAlignmentReport,
    TypeResolution,
    levenshtein_similarity,
)


@pytest.fixture
def temp_workspace() -> Generator[Path, None, None]:
    """Provides a fresh isolated temporary directory for test file generation."""
    temp_dir = Path(tempfile.mkdtemp(prefix="datapilot_test_reconcile_"))
    try:
        yield temp_dir
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


class TestFolderScanner:
    """Tests for multi-format discovery, SHA-256 hashing, and period inference."""

    def test_infer_period_patterns(self):
        # ISO YYYY-MM
        assert FolderScanner.infer_period("sales_2024-01.csv") == "2024-01"
        assert FolderScanner.infer_period("revenue_2024_02.parquet") == "2024-02"
        assert FolderScanner.infer_period("txns_202403.xlsx") == "2024-03"

        # Month name + Year
        assert FolderScanner.infer_period("customers_Jan2024.csv") == "2024-01"
        assert FolderScanner.infer_period("customers_February_2024.tsv") == "2024-02"
        assert FolderScanner.infer_period("data_2024_Mar.csv") == "2024-03"

        # Quarters
        assert FolderScanner.infer_period("q1_report_2024.csv") == "2024-Q1"
        assert FolderScanner.infer_period("financials_2024Q3.parquet") == "2024-Q3"
        assert FolderScanner.infer_period("sales_2024-Q4.xlsx") == "2024-Q4"

        # Fiscal periods
        assert FolderScanner.infer_period("ledger_FY24_P1.csv") == "FY2024-P01"
        assert FolderScanner.infer_period("balance_FY2024-P12.xlsx") == "FY2024-P12"

        # Non-matching returns None
        assert FolderScanner.infer_period("random_unrelated_file.csv") is None

    def test_scan_directory_mixed_formats(self, temp_workspace: Path):
        # Create nested folders
        sub1 = temp_workspace / "2024-01"
        sub2 = temp_workspace / "subfolder" / "nested"
        sub1.mkdir(parents=True)
        sub2.mkdir(parents=True)

        # Create CSV
        csv_file = sub1 / "cust_2024-01.csv"
        csv_file.write_text("cust_id,amount\n101,50.0\n102,75.0\n", encoding="utf-8")

        # Create TSV
        tsv_file = sub1 / "txns_2024-02.tsv"
        tsv_file.write_text("client_id\ttxn_amt\n103\t120.5\n", encoding="utf-8")

        # Create Excel
        excel_file = sub2 / "orders_2024-03.xlsx"
        pd.DataFrame({"customer_number": ["104"], "total": [200.0]}).to_excel(
            excel_file, index=False
        )

        # Create Parquet
        parquet_file = sub2 / "metrics_2024-04.parquet"
        pd.DataFrame({"account_id": [105], "price": [350.0]}).to_parquet(parquet_file)

        # Create ignored files (temporary office lock and hidden file)
        (temp_workspace / "~$locked.xlsx").write_text("lock", encoding="utf-8")
        (temp_workspace / ".hidden_file.csv").write_text("hidden", encoding="utf-8")
        (temp_workspace / "notes.txt").write_text("not tabular", encoding="utf-8")

        discovered = FolderScanner.scan_directory(str(temp_workspace), recursive=True)

        assert len(discovered) == 4
        formats = {d.file_format for d in discovered}
        assert formats == {"CSV", "TSV", "EXCEL", "PARQUET"}

        # Verify sorted chronologically
        periods = [d.inferred_period for d in discovered]
        assert periods == ["2024-01", "2024-02", "2024-03", "2024-04"]

        # Verify SHA-256 is 64 hex chars
        for d in discovered:
            assert len(d.sha256_hash) == 64
            assert d.file_size_bytes > 0


class TestMultiFormatFileLoader:
    """Tests file loading across CSV, TSV, Excel, and Parquet with delimiter detection."""

    def test_load_csv_and_tsv(self, temp_workspace: Path):
        csv_path = temp_workspace / "test.csv"
        csv_path.write_text("cust_id,amount,name\n1,10.5,Alice\n2,20.0,Bob\n", encoding="utf-8")

        f_csv = DiscoveredFile(
            file_path=str(csv_path),
            file_name="test.csv",
            file_format="CSV",
            file_size_bytes=csv_path.stat().st_size,
            sha256_hash=FolderScanner.compute_sha256(str(csv_path)),
            inferred_period="2024-01",
            modified_timestamp=csv_path.stat().st_mtime,
        )

        df, res = MultiFormatFileLoader.load_file(f_csv)
        assert res.status == "SUCCESS"
        assert res.row_count == 2
        assert "_datapilot_source_file" in df.columns
        assert df["_datapilot_source_period"].iloc[0] == "2024-01"

    def test_load_excel_and_parquet(self, temp_workspace: Path):
        # Excel
        xlsx_path = temp_workspace / "test.xlsx"
        pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]}).to_excel(xlsx_path, index=False)

        f_xlsx = DiscoveredFile(
            file_path=str(xlsx_path),
            file_name="test.xlsx",
            file_format="EXCEL",
            file_size_bytes=xlsx_path.stat().st_size,
            sha256_hash=FolderScanner.compute_sha256(str(xlsx_path)),
            inferred_period="2024-02",
            modified_timestamp=xlsx_path.stat().st_mtime,
        )
        df_xl, res_xl = MultiFormatFileLoader.load_file(f_xlsx)
        assert res_xl.status == "SUCCESS"
        assert res_xl.row_count == 3
        assert df_xl["_datapilot_source_file"].iloc[0] == "test.xlsx"

        # Parquet
        pq_path = temp_workspace / "test.parquet"
        pd.DataFrame({"p": ["a", "b"], "q": [10, 20]}).to_parquet(pq_path)
        f_pq = DiscoveredFile(
            file_path=str(pq_path),
            file_name="test.parquet",
            file_format="PARQUET",
            file_size_bytes=pq_path.stat().st_size,
            sha256_hash=FolderScanner.compute_sha256(str(pq_path)),
            inferred_period="2024-03",
            modified_timestamp=pq_path.stat().st_mtime,
        )
        df_pq, res_pq = MultiFormatFileLoader.load_file(f_pq)
        assert res_pq.status == "SUCCESS"
        assert res_pq.row_count == 2


class TestSchemaAlignmentEngine:
    """Tests column synonym resolution, Levenshtein matching, and type resolution."""

    def test_levenshtein_similarity(self):
        assert levenshtein_similarity("customer_id", "customer_id") == 1.0
        assert levenshtein_similarity("customer_id", "customr_id") >= 0.85
        assert levenshtein_similarity("customer_id", "custmr_id") >= 0.80
        assert levenshtein_similarity("abc", "xyz") == 0.0

    def test_synonym_resolution_clusters(self):
        # Synonyms in business cluster for customer_id
        df1 = pd.DataFrame({"cust_id": [1, 2], "txn_amt": [10.0, 20.0]})
        df2 = pd.DataFrame({"customer_number": [3, 4], "amount": [30.0, 40.0]})
        df3 = pd.DataFrame({"client_id": [5, 6], "total": [50.0, 60.0]})

        dfs = {"file1.csv": df1, "file2.csv": df2, "file3.csv": df3}
        report = SchemaAlignmentEngine.align_schemas(dfs)

        assert "customer_id" in report.canonical_columns
        assert "amount" in report.canonical_columns

        # Verify all source columns mapped
        mapped_targets = {m.canonical_name for m in report.synonym_mappings}
        assert mapped_targets == {"customer_id", "amount"}

    def test_type_divergence_resolution(self):
        # Month 1: cust_id as integer
        df1 = pd.DataFrame({"cust_id": [101, 102], "amount": [10.0, 20.0]})
        # Month 2: cust_id as string/object with alphanumeric IDs
        df2 = pd.DataFrame({"cust_id": ["CUST-103", "CUST-104"], "amount": [30.0, 40.0]})

        dfs = {"m1.csv": df1, "m2.csv": df2}
        report = SchemaAlignmentEngine.align_schemas(dfs)

        # cust_id should resolve to safe string/object supertype
        cust_res = next(r for r in report.type_resolutions if r.column == "customer_id")
        assert cust_res.resolved_type == "string"
        assert cust_res.coercion_applied is True

    def test_master_dataset_consolidation(self):
        df1 = pd.DataFrame({
            "cust_id": [101, 102],
            "amount": [15.5, 25.0],
            "_datapilot_source_file": ["m1.csv", "m1.csv"],
            "_datapilot_source_period": ["2024-01", "2024-01"],
        })
        # Month 2 has an additional column "status" and uses "client_id"
        df2 = pd.DataFrame({
            "client_id": [103, 104],
            "total": [35.0, 45.0],
            "status": ["COMPLETED", "PENDING"],
            "_datapilot_source_file": ["m2.csv", "m2.csv"],
            "_datapilot_source_period": ["2024-02", "2024-02"],
        })

        dfs = {"m1.csv": df1, "m2.csv": df2}
        report = SchemaAlignmentEngine.align_schemas(dfs)
        master_df = ConsolidatedDatasetBuilder.consolidate_datasets(dfs, report)

        assert len(master_df) == 4
        assert "customer_id" in master_df.columns
        assert "amount" in master_df.columns
        assert "status" in master_df.columns

        # Verify row 0 (from m1) has null for status
        assert pd.isna(master_df["status"].iloc[0])
        # Verify row 2 (from m2) has COMPLETED for status
        assert master_df["status"].iloc[2] == "COMPLETED"

        # Verify provenance columns
        assert master_df["_datapilot_source_file"].tolist() == [
            "m1.csv", "m1.csv", "m2.csv", "m2.csv"
        ]


class TestCrossFileDriftDetector:
    """Tests sequential volume anomalies, metric drift, missing periods, and Tukey outliers."""

    def test_detect_missing_periods_months(self):
        # Missing 2024-03 and 2024-04
        periods = ["2024-01", "2024-02", "2024-05"]
        missing = CrossFileDriftDetector.detect_missing_periods(periods)
        assert missing == ["2024-03", "2024-04"]

    def test_detect_missing_periods_quarters(self):
        # Missing 2024-Q2
        periods = ["2024-Q1", "2024-Q3", "2024-Q4"]
        missing = CrossFileDriftDetector.detect_missing_periods(periods)
        assert missing == ["2024-Q2"]

    def test_detect_missing_periods_fiscal(self):
        # Missing FY2024-P02
        periods = ["FY2024-P01", "FY2024-P03"]
        missing = CrossFileDriftDetector.detect_missing_periods(periods)
        assert missing == ["FY2024-P02"]

    def test_detect_volume_anomalies_spike_and_drop(self):
        # 100 -> 5000 is +4900% spike; 5000 -> 500 is -90% drop
        volumes = [
            ("2024-01", 100),
            ("2024-02", 5000),
            ("2024-03", 500),
        ]
        anomalies = CrossFileDriftDetector.detect_volume_anomalies(volumes, threshold=0.50)
        assert len(anomalies) == 2
        assert anomalies[0]["anomaly_type"] == "SPIKE"
        assert anomalies[0]["period_current"] == "2024-02"
        assert anomalies[1]["anomaly_type"] == "DROP"
        assert anomalies[1]["period_current"] == "2024-03"

    def test_detect_metric_drift_bessel(self):
        # Period 1: mean 50, std ~5
        df1 = pd.DataFrame({"amount": [45.0, 48.0, 52.0, 55.0]})
        # Period 2: mean 150 (3x shift)
        df2 = pd.DataFrame({"amount": [140.0, 150.0, 160.0, 150.0]})

        period_dfs = [("2024-01", df1), ("2024-02", df2)]
        drifts = CrossFileDriftDetector.detect_metric_drift(period_dfs, shift_threshold=0.25)

        assert len(drifts) == 1
        assert drifts[0]["column"] == "amount"
        assert drifts[0]["mean_shift_pct"] == 200.0  # (150-50)/50 = 2.0 = 200%

    def test_detect_tukey_outliers(self):
        # Uniform amounts with one extreme transaction
        normal_vals = list(range(100, 200))
        normal_vals.append(10000)  # Extreme outlier
        df = pd.DataFrame({"amount": normal_vals})

        outliers = CrossFileDriftDetector.detect_outliers(df, k=1.5)
        assert len(outliers) == 1
        assert outliers[0]["column"] == "amount"
        assert outliers[0]["outlier_count"] >= 1
        assert outliers[0]["max_outlier"] == 10000.0

    def test_schema_evolution_tracking(self):
        df1 = pd.DataFrame({"col_a": [1], "col_b": [2]})
        df2 = pd.DataFrame({"col_b": [2], "col_c": [3]})  # col_a dropped, col_c added

        period_dfs = [("2024-01", df1), ("2024-02", df2)]
        evolutions = CrossFileDriftDetector.track_schema_evolution(period_dfs)

        assert len(evolutions) == 1
        assert evolutions[0]["added_columns"] == ["col_c"]
        assert evolutions[0]["dropped_columns"] == ["col_a"]


class TestCustomerFolderReconcilerE2E:
    """End-to-end integration and adversarial tests."""

    def test_end_to_end_reconciliation(self, temp_workspace: Path):
        # Build 3 months of files with various formats and synonym variations
        m1_file = temp_workspace / "sales_2024-01.csv"
        m1_file.write_text(
            "cust_id,txn_amt,date\n1001,100.0,2024-01-10\n1002,150.0,2024-01-15\n",
            encoding="utf-8",
        )

        m2_file = temp_workspace / "sales_2024-02.xlsx"
        pd.DataFrame({
            "customer_number": [1003, 1004],
            "amount": [200.0, 250.0],
            "transaction_date": ["2024-02-10", "2024-02-15"],
            "status": ["PAID", "PAID"],
        }).to_excel(m2_file, index=False)

        m3_file = temp_workspace / "sales_2024-04.parquet"  # Intentionally skip month 03
        pd.DataFrame({
            "client_id": ["CUST-1005", "CUST-1006"],
            "total": [300.0, 50000.0],  # Outlier transaction: 50,000
            "order_date": ["2024-04-10", "2024-04-15"],
        }).to_parquet(m3_file)

        reconciler = CustomerFolderReconciler()
        master_df, result = reconciler.reconcile_folder(str(temp_workspace))

        # Check master DataFrame
        assert len(master_df) == 6
        assert "customer_id" in master_df.columns
        assert "amount" in master_df.columns
        assert "transaction_date" in master_df.columns
        assert "_datapilot_source_file" in master_df.columns
        assert "_datapilot_source_period" in master_df.columns

        # Verify type reconciliation (int + string -> string)
        assert master_df["customer_id"].dtype == "string"

        # Check drift results
        drift = result.drift_analysis
        # Missing 2024-03 must be detected
        assert "2024-03" in drift.missing_periods

        # Outlier transaction (50,000) must be detected in amount
        outliers = drift.outliers_detected
        amount_outlier = next((o for o in outliers if o["column"] == "amount"), None)
        assert amount_outlier is not None
        assert amount_outlier["max_outlier"] == 50000.0

    def test_adversarial_non_existent_directory(self):
        reconciler = CustomerFolderReconciler()
        with pytest.raises(FileNotFoundError):
            reconciler.reconcile_folder("C:/path_that_definitely_does_not_exist_xyz123")

    def test_adversarial_empty_directory(self, temp_workspace: Path):
        reconciler = CustomerFolderReconciler()
        with pytest.raises(ValueError, match="No supported data files"):
            reconciler.reconcile_folder(str(temp_workspace))

    def test_adversarial_only_non_data_files(self, temp_workspace: Path):
        (temp_workspace / "readme.txt").write_text("Hello", encoding="utf-8")
        (temp_workspace / "document.pdf").write_bytes(b"%PDF-1.4 dummy")
        (temp_workspace / "image.png").write_bytes(b"\x89PNG dummy")

        reconciler = CustomerFolderReconciler()
        with pytest.raises(ValueError, match="No supported data files"):
            reconciler.reconcile_folder(str(temp_workspace))

    def test_adversarial_corrupted_file_with_valid_files(self, temp_workspace: Path):
        # Valid CSV
        valid_csv = temp_workspace / "valid_2024-01.csv"
        valid_csv.write_text("cust_id,amount\n1,100\n2,200\n", encoding="utf-8")

        # Corrupted CSV (binary null bytes / garbage)
        corrupted_csv = temp_workspace / "corrupted_2024-02.csv"
        corrupted_csv.write_bytes(b"\x00\xff\xfe\x00\x01\x02\x03\x04")

        reconciler = CustomerFolderReconciler()
        master_df, result = reconciler.reconcile_folder(str(temp_workspace))

        # Successfully ingested valid file
        assert len(master_df) == 2
        # Failed file recorded in ingest receipts
        failed_results = [r for r in result.ingest_results if r.status == "FAILED"]
        assert len(failed_results) == 1
        assert failed_results[0].discovered_file.file_name == "corrupted_2024-02.csv"

    def test_infer_period_ambiguous_without_hardcoded_year(self):
        """Verify standalone month/quarter does not assume hardcoded 2024 and resolves via row timestamps."""
        # 1. Standalone month without year or dataframe returns explicit ambiguous indicator
        amb_m = FolderScanner.infer_period("sales_january.csv")
        assert amb_m == "AMBIGUOUS_PERIOD:JANUARY"
        assert "2024" not in amb_m

        # 2. Standalone quarter without year returns explicit ambiguous indicator
        amb_q = FolderScanner.infer_period("q3_financials.csv")
        assert amb_q == "AMBIGUOUS_PERIOD:Q3"
        assert "2024" not in amb_q

        # 3. Dynamic year derivation from row-level dates
        df_2026 = pd.DataFrame({"txn_date": ["2026-01-05", "2026-01-15", "2026-01-25"]})
        resolved_m = FolderScanner.infer_period("sales_january.csv", df=df_2026)
        assert resolved_m == "2026-01"

        df_2025_q = pd.DataFrame({"created_at": ["2025-07-01", "2025-08-01"]})
        resolved_q = FolderScanner.infer_period("q3_report.csv", df=df_2025_q)
        assert resolved_q == "2025-Q3"

        # 4. Explicit year column
        df_year_col = pd.DataFrame({"year": [2027, 2027], "val": [1, 2]})
        resolved_yr = FolderScanner.infer_period("march_metrics.xlsx", df=df_year_col)
        assert resolved_yr == "2027-03"

    def test_rejection_of_silent_retail_synonym_merging(self):
        """Verify retail domain concepts (price, revenue, delivery_status) are NOT silently consolidated."""
        df1 = pd.DataFrame({"amount": [100.0], "price": [10.0], "delivery_status": ["DELIVERED"]})
        df2 = pd.DataFrame({"revenue": [5000.0], "payment_status": ["SETTLED"]})

        report = SchemaAlignmentEngine.align_schemas({"f1.csv": df1, "f2.csv": df2})

        # 'price' and 'revenue' must NOT be silently collapsed into 'amount'
        assert "price" in report.canonical_columns
        assert "revenue" in report.canonical_columns
        assert "amount" in report.canonical_columns

        # 'delivery_status' and 'payment_status' must NOT be silently merged
        assert "delivery_status" in report.canonical_columns
        assert "payment_status" in report.canonical_columns

    def test_e2e_reconciliation_with_utf16_and_ambiguous_period_resolution(self, temp_workspace: Path):
        """Verify end-to-end reconciliation with UTF-16 files and row-level period derivation."""
        # UTF-16 LE CSV file with standalone month in filename
        utf16_file = temp_workspace / "january_orders.csv"
        csv_text = "cust_id,amount,txn_date\n101,55.0,2025-01-10\n102,95.0,2025-01-20\n"
        utf16_file.write_bytes(csv_text.encode("utf-16"))

        # Second file with explicit 2025-02
        feb_file = temp_workspace / "sales_2025-02.csv"
        feb_file.write_text("cust_id,amount,txn_date\n103,150.0,2025-02-15\n", encoding="utf-8")

        reconciler = CustomerFolderReconciler()
        master_df, result = reconciler.reconcile_folder(str(temp_workspace))

        assert result.status == "SUCCESS"
        assert len(master_df) == 3
        assert result.master_row_count == 3

        # Period for january_orders must be dynamically derived as 2025-01 from row timestamps
        ingest_jan = next(r for r in result.ingest_results if r.discovered_file.file_name == "january_orders.csv")
        assert ingest_jan.discovered_file.inferred_period == "2025-01"
        assert "2024" not in ingest_jan.discovered_file.inferred_period
