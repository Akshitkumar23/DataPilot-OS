"""
DataPilot OS — 10x Hero Workflow: Customer Folder Batch Reconciler.
Pillar 6: Mixed-Format Ingestion, Schema Reconciliation, & Sequential Drift Engine.

Provides automated multi-file ingestion across CSV, TSV, Excel, and Parquet formats,
dynamic column synonym alignment, cross-period type reconciliation, sequential drift detection,
and master dataset consolidation with complete cryptographic audit provenance.
"""

import csv
import hashlib
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

# Supported file extensions
SUPPORTED_EXTENSIONS = {
    ".csv": "CSV",
    ".tsv": "TSV",
    ".xlsx": "EXCEL",
    ".xls": "EXCEL",
    ".parquet": "PARQUET",
    ".pq": "PARQUET",
}

MONTH_MAP = {
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}


class DiscoveredFile(BaseModel):
    """Metadata for a discovered tabular data file within the target folder tree."""
    model_config = ConfigDict(extra="ignore")

    file_path: str
    file_name: str
    file_format: str  # "CSV" | "TSV" | "EXCEL" | "PARQUET"
    file_size_bytes: int
    sha256_hash: str
    inferred_period: Optional[str] = None
    modified_timestamp: float


class FileIngestResult(BaseModel):
    """Result and metadata of loading a single file into memory."""
    model_config = ConfigDict(extra="ignore")

    discovered_file: DiscoveredFile
    row_count: int
    column_count: int
    columns: List[str]
    dtypes: Dict[str, str]
    load_duration_ms: float
    status: str  # "SUCCESS" | "FAILED"
    error_message: Optional[str] = None


class FolderScanner:
    """
    Recursively scans folders for tabular data files, extracts chronological periods,
    and computes SHA-256 fingerprints.
    """

    @staticmethod
    def compute_sha256(file_path: str) -> str:
        """Compute cryptographic SHA-256 digest of file contents."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    @classmethod
    def infer_period(cls, text: str) -> Optional[str]:
        """
        Extract chronological period from file name or directory name.
        Supports:
          - ISO format: 2024-01, 2024_01, 202401
          - Month-Year: Jan2024, January_2024, 2024-Jan, 2024_January
          - Quarters: 2024Q1, 2024-Q1, Q1_2024
          - Fiscal Periods: FY24_P1, FY2024-P01, FY24P03
          - Year-only: 2024
        """
        clean_text = text.strip()

        # 1. Fiscal period: FY24_P1, FY2024-P01, fy24p3
        fy_match = re.search(r"(?:^|[\W_])[Ff][Yy][-_. ]?(\d{2,4})[-_. ]?[Pp]([0-9]{1,2})(?:[\W_]|$)", clean_text)
        if fy_match:
            raw_fy, raw_p = fy_match.groups()
            fy_year = f"20{raw_fy}" if len(raw_fy) == 2 else raw_fy
            return f"FY{fy_year}-P{raw_p.zfill(2)}"

        # 2. Quarter: 2024Q1, 2024-Q1, 2024_q2
        q_match1 = re.search(r"(?:^|[\W_])(20\d{2})[-_. ]?[Qq]([1-4])(?:[\W_]|$)", clean_text)
        if q_match1:
            year, q = q_match1.groups()
            return f"{year}-Q{q}"

        q_match2 = re.search(r"(?:^|[\W_])[Qq]([1-4])[-_. ]?(20\d{2})(?:[\W_]|$)", clean_text)
        if q_match2:
            q, year = q_match2.groups()
            return f"{year}-Q{q}"

        # 3. YYYY-MM: 2024-01, 2024_05, 2024.12
        ym_match = re.search(r"(?:^|[\W_])(20\d{2})[-_.](0[1-9]|1[0-2])(?:[\W_]|$)", clean_text)
        if ym_match:
            year, month = ym_match.groups()
            return f"{year}-{month.zfill(2)}"

        # 4. YYYYMM (e.g., 202401, 202412) preceded or followed by non-digits
        ym_compact = re.search(r"(?:^|[^\d])(20\d{2})(0[1-9]|1[0-2])(?:[^\d]|$)", clean_text)
        if ym_compact:
            year, month = ym_compact.groups()
            return f"{year}-{month.zfill(2)}"

        # 5. Month name + Year: Jan2024, January_2024, Jan_24
        month_names = "|".join(MONTH_MAP.keys())
        my_match = re.search(rf"(?:^|[\W_])({month_names})[-_. ]?(20\d{2}|\d{{2}})(?:[\W_]|$)", clean_text, re.IGNORECASE)
        if my_match:
            m_str, y_str = my_match.groups()
            month_num = MONTH_MAP[m_str.lower()]
            full_year = f"20{y_str}" if len(y_str) == 2 else y_str
            return f"{full_year}-{month_num}"

        # 6. Year + Month name: 2024_Jan, 2024-January
        ym_name_match = re.search(rf"(?:^|[\W_])(20\d{2})[-_. ]?({month_names})(?:[\W_]|$)", clean_text, re.IGNORECASE)
        if ym_name_match:
            y_str, m_str = ym_name_match.groups()
            month_num = MONTH_MAP[m_str.lower()]
            return f"{y_str}-{month_num}"

        # 7. Year-only: 2024
        y_match = re.search(r"(?:^|[\W_])(20\d{2})(?:[\W_]|$)", clean_text)
        if y_match:
            return y_match.group(1)

        return None

    @classmethod
    def scan_directory(cls, folder_path: str, recursive: bool = True) -> List[DiscoveredFile]:
        """
        Scans a directory for supported tabular data files.
        Raises FileNotFoundError if path does not exist.
        Raises ValueError if no valid data files are discovered.
        """
        target_dir = Path(folder_path)
        if not target_dir.exists() or not target_dir.is_dir():
            raise FileNotFoundError(f"Target directory does not exist or is not a directory: {folder_path}")

        discovered: List[DiscoveredFile] = []

        # Walker
        walk_iter = target_dir.rglob("*") if recursive else target_dir.glob("*")

        for item in walk_iter:
            if not item.is_file():
                continue

            # Ignore hidden files, temporary office locks (~$), or items inside hidden folders
            if item.name.startswith(".") or item.name.startswith("~$") or item.name.endswith(".tmp"):
                continue

            parts = item.parts
            if any(part.startswith(".") for part in parts[:-1]):
                continue

            ext = item.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            file_format = SUPPORTED_EXTENSIONS[ext]
            stat = item.stat()
            file_size = stat.st_size
            mod_time = stat.st_mtime

            # Compute SHA-256 fingerprint
            try:
                file_hash = cls.compute_sha256(str(item))
            except Exception as e:
                logger.warning(f"Could not hash file {item}: {e}")
                continue

            # Period inference: check file name first, then parent directory name
            inferred_period = cls.infer_period(item.stem)
            if not inferred_period and item.parent != target_dir:
                inferred_period = cls.infer_period(item.parent.name)

            discovered.append(
                DiscoveredFile(
                    file_path=str(item.resolve()),
                    file_name=item.name,
                    file_format=file_format,
                    file_size_bytes=file_size,
                    sha256_hash=file_hash,
                    inferred_period=inferred_period,
                    modified_timestamp=mod_time,
                )
            )

        if not discovered:
            raise ValueError(
                f"No supported data files (.csv, .tsv, .xlsx, .xls, .parquet, .pq) found in: {folder_path}"
            )

        # Sort chronologically by inferred period, falling back to file name
        discovered.sort(
            key=lambda f: (
                0 if f.inferred_period else 1,
                f.inferred_period or "9999-99",
                f.file_name.lower(),
            )
        )

        return discovered


class MultiFormatFileLoader:
    """
    Ingests tabular data across delimited text (CSV/TSV), Excel, and Parquet formats
    with automatic delimiter detection and encoding fallbacks.
    Tags loaded DataFrames with provenance tracking columns.
    """

    SUPPORTED_ENCODINGS = ["utf-8", "utf-8-sig", "latin1", "cp1252"]

    @classmethod
    def load_file(cls, file_info: DiscoveredFile) -> Tuple[pd.DataFrame, FileIngestResult]:
        """
        Loads a single discovered file into a pandas DataFrame.
        Returns the DataFrame and a detailed FileIngestResult.
        """
        start_time = time.perf_counter()
        df: Optional[pd.DataFrame] = None
        error_msg: Optional[str] = None

        try:
            if file_info.file_format in ("CSV", "TSV"):
                df = cls._load_delimited(file_info)
            elif file_info.file_format == "EXCEL":
                df = cls._load_excel(file_info)
            elif file_info.file_format == "PARQUET":
                df = cls._load_parquet(file_info)
            else:
                raise ValueError(f"Unsupported file format: {file_info.file_format}")

            # Append provenance tracking columns
            df["_datapilot_source_file"] = file_info.file_name
            df["_datapilot_source_period"] = file_info.inferred_period or "UNKNOWN"

            duration_ms = (time.perf_counter() - start_time) * 1000.0
            result = FileIngestResult(
                discovered_file=file_info,
                row_count=len(df),
                column_count=len(df.columns),
                columns=[str(c) for c in df.columns],
                dtypes={str(c): str(t) for c, t in df.dtypes.items()},
                load_duration_ms=round(duration_ms, 2),
                status="SUCCESS",
                error_message=None,
            )
            return df, result

        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error(f"Failed to load file {file_info.file_path}: {e}")
            empty_df = pd.DataFrame()
            result = FileIngestResult(
                discovered_file=file_info,
                row_count=0,
                column_count=0,
                columns=[],
                dtypes={},
                load_duration_ms=round(duration_ms, 2),
                status="FAILED",
                error_message=str(e),
            )
            return empty_df, result

    @classmethod
    def _load_delimited(cls, file_info: DiscoveredFile) -> pd.DataFrame:
        """Loads delimited CSV/TSV with delimiter sniffing and encoding fallback."""
        last_exception = None

        for encoding in cls.SUPPORTED_ENCODINGS:
            try:
                # Detect delimiter if TSV or sniff
                if file_info.file_format == "TSV":
                    return pd.read_csv(file_info.file_path, sep="\t", encoding=encoding)

                # Sniff delimiter from first 8KB
                with open(file_info.file_path, "r", encoding=encoding, errors="replace") as f:
                    sample = f.read(8192)

                delimiter = ","
                if sample:
                    try:
                        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
                        delimiter = dialect.delimiter
                    except Exception:
                        # Fallback frequency count
                        counts = {
                            ",": sample.count(","),
                            "\t": sample.count("\t"),
                            ";": sample.count(";"),
                            "|": sample.count("|"),
                        }
                        best_delim = max(counts, key=counts.get)
                        if counts[best_delim] > 0:
                            delimiter = best_delim

                return pd.read_csv(file_info.file_path, sep=delimiter, encoding=encoding)
            except Exception as e:
                last_exception = e
                continue

        raise last_exception or RuntimeError(f"Unable to read delimited file: {file_info.file_path}")

    @classmethod
    def _load_excel(cls, file_info: DiscoveredFile) -> pd.DataFrame:
        """Loads Excel workbook (first sheet)."""
        return pd.read_excel(file_info.file_path, sheet_name=0)

    @classmethod
    def _load_parquet(cls, file_info: DiscoveredFile) -> pd.DataFrame:
        """Loads Parquet file."""
        return pd.read_parquet(file_info.file_path)
