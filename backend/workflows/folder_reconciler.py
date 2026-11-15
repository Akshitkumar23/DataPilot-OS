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

# Domain dictionary of business synonym clusters for schema alignment
BUSINESS_SYNONYM_CLUSTERS: Dict[str, Set[str]] = {
    "customer_id": {
        "cust_id", "customer_id", "customer_number", "cust_no", "cust_num",
        "client_id", "account_id", "acct_num", "acct_id", "cid", "user_id",
    },
    "transaction_date": {
        "date", "txn_date", "transaction_date", "order_date", "invoice_date",
        "timestamp", "tx_date", "payment_date", "event_date", "created_at",
    },
    "amount": {
        "amount", "txn_amt", "transaction_amount", "total", "sales", "revenue",
        "price", "amt", "order_amount", "subtotal", "gross_amount", "net_amount",
    },
    "customer_name": {
        "cust_name", "customer_name", "client_name", "account_name",
        "full_name", "name", "client", "customer",
    },
    "email": {
        "email", "cust_email", "customer_email", "email_address",
        "client_email", "contact_email",
    },
    "status": {
        "status", "order_status", "txn_status", "state", "stage",
        "payment_status", "delivery_status",
    },
}


def levenshtein_similarity(s1: str, s2: str) -> float:
    """
    Computes exact Levenshtein similarity ratio between 0.0 and 1.0.
    1.0 means identical, 0.0 means completely disjoint.
    """
    s1, s2 = s1.lower().strip(), s2.lower().strip()
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0

    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j

    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    dist = dp[len1][len2]
    max_len = max(len1, len2)
    return round(1.0 - (dist / max_len), 4)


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


class ColumnSynonymMapping(BaseModel):
    """Mapping record from a file's raw column name to its canonical reconciled name."""
    model_config = ConfigDict(extra="ignore")

    canonical_name: str
    source_name: str
    source_file: str
    match_confidence: float
    strategy: str  # "EXACT" | "NORMALIZED" | "SYNONYM_DICT" | "LEVENSHTEIN"


class TypeResolution(BaseModel):
    """Type resolution record for a canonical column across multiple source files."""
    model_config = ConfigDict(extra="ignore")

    column: str
    original_types: Dict[str, str]
    resolved_type: str
    coercion_applied: bool
    uncoerced_nulls_created: int = 0


class SchemaAlignmentReport(BaseModel):
    """Audit report of schema alignment across all ingested files."""
    model_config = ConfigDict(extra="ignore")

    canonical_columns: List[str]
    synonym_mappings: List[ColumnSynonymMapping]
    type_resolutions: List[TypeResolution]
    missing_fields_by_file: Dict[str, List[str]]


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


class SchemaAlignmentEngine:
    """
    Intelligently discovers canonical column headers, aligns synonym variations,
    resolves cross-file type divergences into safe supertypes, and generates
    detailed alignment audit ledgers.
    """

    @staticmethod
    def normalize_header(header: str) -> str:
        """
        Normalize header string: lowercase, strip punctuation, replace spaces/dashes with underscores.
        """
        h = header.strip().lower()
        h = re.sub(r"[\s\-.]+", "_", h)
        h = re.sub(r"[^\w_]", "", h)
        return h.strip("_")

    @classmethod
    def find_synonym_match(
        cls,
        source_col: str,
        existing_canonical: List[str],
    ) -> Tuple[str, float, str]:
        """
        Attempts to match a source column to an existing canonical name or known business cluster.
        Returns: (canonical_name, confidence, strategy)
        """
        norm_source = cls.normalize_header(source_col)

        # 1. Exact match against existing canonical
        for canon in existing_canonical:
            if source_col == canon:
                return canon, 1.0, "EXACT"

        # 2. Normalized match against existing canonical
        for canon in existing_canonical:
            if norm_source == cls.normalize_header(canon):
                return canon, 1.0, "NORMALIZED"

        # 3. Known business synonym dictionary cluster match
        for cluster_canonical, synonyms in BUSINESS_SYNONYM_CLUSTERS.items():
            if norm_source in synonyms or source_col.lower() in synonyms:
                # If an existing canonical column already represents this cluster, reuse it
                for canon in existing_canonical:
                    if cls.normalize_header(canon) in synonyms or canon == cluster_canonical:
                        return canon, 1.0, "SYNONYM_DICT"
                return cluster_canonical, 1.0, "SYNONYM_DICT"

        # 4. Suffix/Prefix stripped match
        stripped = re.sub(r"^(id_|num_|cust_|customer_)", "", norm_source)
        stripped = re.sub(r"(_id|_number|_num|_amt|_amount|_date|_name)$", "", stripped)
        if stripped:
            for canon in existing_canonical:
                canon_stripped = re.sub(r"^(id_|num_|cust_|customer_)", "", cls.normalize_header(canon))
                canon_stripped = re.sub(r"(_id|_number|_num|_amt|_amount|_date|_name)$", "", canon_stripped)
                if stripped == canon_stripped and len(stripped) >= 3:
                    return canon, 0.90, "NORMALIZED"

        # 5. Levenshtein distance match against existing canonicals (threshold >= 0.85)
        best_canon = None
        best_sim = 0.0
        for canon in existing_canonical:
            sim = levenshtein_similarity(norm_source, cls.normalize_header(canon))
            if sim > best_sim:
                best_sim = sim
                best_canon = canon

        if best_canon and best_sim >= 0.85:
            return best_canon, best_sim, "LEVENSHTEIN"

        # 6. Default to normalized source column as a new canonical
        return norm_source or source_col, 1.0, "EXACT"

    @classmethod
    def align_schemas(
        cls,
        dataframes_by_file: Dict[str, pd.DataFrame],
    ) -> SchemaAlignmentReport:
        """
        Analyzes schemas across all files, aligns column synonyms, resolves type divergences,
        and produces a comprehensive SchemaAlignmentReport.
        """
        canonical_columns: List[str] = []
        synonym_mappings: List[ColumnSynonymMapping] = []
        file_mapped_canonical: Dict[str, Set[str]] = {f: set() for f in dataframes_by_file}

        # Track types for each canonical column: canonical -> {source_file: dtype_str}
        canonical_type_map: Dict[str, Dict[str, str]] = {}

        # 1. Identify canonical columns and map source columns
        for file_name, df in dataframes_by_file.items():
            for raw_col in df.columns:
                # Skip internal provenance tags
                if str(raw_col).startswith("_datapilot_"):
                    continue

                canonical_name, confidence, strategy = cls.find_synonym_match(
                    str(raw_col),
                    canonical_columns,
                )

                if canonical_name not in canonical_columns:
                    canonical_columns.append(canonical_name)

                mapping = ColumnSynonymMapping(
                    canonical_name=canonical_name,
                    source_name=str(raw_col),
                    source_file=file_name,
                    match_confidence=confidence,
                    strategy=strategy,
                )
                synonym_mappings.append(mapping)
                file_mapped_canonical[file_name].add(canonical_name)

                if canonical_name not in canonical_type_map:
                    canonical_type_map[canonical_name] = {}
                canonical_type_map[canonical_name][file_name] = str(df[raw_col].dtype)

        # 2. Determine missing fields per file
        missing_fields_by_file: Dict[str, List[str]] = {}
        for file_name in dataframes_by_file:
            present = file_mapped_canonical[file_name]
            missing = [c for c in canonical_columns if c not in present]
            missing_fields_by_file[file_name] = missing

        # 3. Resolve cross-file type divergences
        type_resolutions: List[TypeResolution] = []
        for canon_col in canonical_columns:
            types_by_file = canonical_type_map.get(canon_col, {})
            resolved_type, coercion_applied = cls._resolve_supertype(types_by_file)

            type_resolutions.append(
                TypeResolution(
                    column=canon_col,
                    original_types=types_by_file,
                    resolved_type=resolved_type,
                    coercion_applied=coercion_applied,
                    uncoerced_nulls_created=0,
                )
            )

        return SchemaAlignmentReport(
            canonical_columns=canonical_columns,
            synonym_mappings=synonym_mappings,
            type_resolutions=type_resolutions,
            missing_fields_by_file=missing_fields_by_file,
        )

    @classmethod
    def _resolve_supertype(cls, types_by_file: Dict[str, str]) -> Tuple[str, bool]:
        """
        Determines safe common supertype for a column observed with multiple dtypes.
        Returns: (resolved_type, coercion_applied)
        """
        unique_types = set(types_by_file.values())
        if not unique_types:
            return "string", False

        if len(unique_types) == 1:
            raw_t = list(unique_types)[0]
            if "int" in raw_t.lower():
                return "Int64", False
            return raw_t, False

        # Multiple types detected: determine safe supertype
        is_all_numeric = all(
            any(k in t.lower() for k in ("int", "float", "number"))
            for t in unique_types
        )
        if is_all_numeric:
            # Float + Int resolves safely to float64
            return "float64", True

        is_all_datetime = all(
            "datetime" in t.lower() or "timestamp" in t.lower()
            for t in unique_types
        )
        if is_all_datetime:
            return "datetime64[ns]", True

        # Divergent types (e.g., numeric + string/object) resolve to string/object without data loss
        return "string", True


class ConsolidatedDatasetBuilder:
    """
    Consolidates multiple period DataFrames into a unified, reconciled master DataFrame
    using an audit-backed SchemaAlignmentReport.
    """

    @classmethod
    def consolidate_datasets(
        cls,
        dataframes_by_file: Dict[str, pd.DataFrame],
        alignment_report: SchemaAlignmentReport,
    ) -> pd.DataFrame:
        """
        Renames columns to canonical names, applies type coercions, pads missing fields,
        and produces a consolidated master DataFrame.
        """
        if not dataframes_by_file:
            return pd.DataFrame()

        # Build column rename mappings per file
        rename_by_file: Dict[str, Dict[str, str]] = {}
        for m in alignment_report.synonym_mappings:
            if m.source_file not in rename_by_file:
                rename_by_file[m.source_file] = {}
            rename_by_file[m.source_file][m.source_name] = m.canonical_name

        # Map type resolutions for fast lookup
        target_types = {tr.column: tr.resolved_type for tr in alignment_report.type_resolutions}

        aligned_dfs: List[pd.DataFrame] = []

        for file_name, df in dataframes_by_file.items():
            df_copy = df.copy()

            # Apply column renaming
            file_renames = rename_by_file.get(file_name, {})
            df_copy.rename(columns=file_renames, inplace=True)

            # Pad missing canonical columns with typed nulls
            for canon_col in alignment_report.canonical_columns:
                if canon_col not in df_copy.columns:
                    df_copy[canon_col] = pd.NA

            # Apply safe type coercions
            for canon_col in alignment_report.canonical_columns:
                target_t = target_types.get(canon_col)
                if not target_t:
                    continue

                if target_t in ("string", "str"):
                    # Preserve None/NA as nulls
                    df_copy[canon_col] = df_copy[canon_col].astype("string")
                elif target_t in ("float", "float64"):
                    df_copy[canon_col] = pd.to_numeric(df_copy[canon_col], errors="coerce").astype(float)
                elif target_t in ("int", "int64", "Int64"):
                    df_copy[canon_col] = pd.to_numeric(df_copy[canon_col], errors="coerce").astype("Int64")
                elif "datetime" in target_t:
                    df_copy[canon_col] = pd.to_datetime(df_copy[canon_col], errors="coerce")

            aligned_dfs.append(df_copy)

        master_df = pd.concat(aligned_dfs, ignore_index=True)

        # Ensure ordered canonical columns with provenance columns at the end
        provenance_cols = [c for c in master_df.columns if c.startswith("_datapilot_")]
        ordered_cols = [c for c in alignment_report.canonical_columns if c in master_df.columns] + provenance_cols
        remaining_cols = [c for c in master_df.columns if c not in ordered_cols]

        master_df = master_df[ordered_cols + remaining_cols]
        return master_df
