"""
DataPilot OS — Multi-Format Dataset Loader.
Loads CSV, XLSX, XLS, JSON, Parquet, SQLite, DuckDB formats.
Returns DataLoadResult with dataframe + metadata.
Never silently modifies data — always reports what was done.
"""

import os
import hashlib
import zipfile
import pandas as pd
import sqlite3
import duckdb
from enum import Enum
from typing import Optional, Tuple, List, Any
from pydantic import BaseModel, Field

class SupportedFormat(str, Enum):
    CSV = "CSV"
    XLSX = "XLSX"
    XLS = "XLS"
    JSON = "JSON"
    PARQUET = "PARQUET"
    SQLITE = "SQLITE"
    DUCKDB = "DUCKDB"

class DataLoadResult(BaseModel):
    success: bool
    format: SupportedFormat
    row_count: int = 0
    column_count: int = 0
    file_path: str
    file_size_bytes: int = 0
    file_hash: str = ""
    encoding: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    error: Optional[str] = None
    sheet_name: Optional[str] = None
    available_sheets: List[str] = Field(default_factory=list)

class DatasetLoader:
    @staticmethod
    def _detect_utf16_encoding(sample: bytes) -> Optional[str]:
        """
        Detects whether sample bytes represent UTF-16 LE or UTF-16 BE text,
        handling both BOM (Byte Order Mark) and BOM-less UTF-16 text.
        Returns 'utf-16-le', 'utf-16-be', or 'utf-16' if valid, else None.
        """
        if len(sample) < 2:
            return None

        # Check BOM signatures
        if sample.startswith(b"\xff\xfe") or sample.startswith(b"\xfe\xff"):
            return "utf-16"

        # Align sample to 16-bit word boundaries
        even_len = (len(sample) // 2) * 2
        if even_len < 4:
            return None
        aligned = sample[:even_len]

        # Check UTF-16 LE: ASCII characters have even byte printable, odd byte null (0x00)
        even_bytes = aligned[0::2]
        odd_bytes = aligned[1::2]
        null_ratio_odd = odd_bytes.count(0) / len(odd_bytes)
        printable_even = sum(1 for b in even_bytes if 0x20 <= b <= 0x7E or b in (0x09, 0x0A, 0x0D)) / len(even_bytes)

        if null_ratio_odd >= 0.50 and printable_even >= 0.50:
            try:
                decoded = aligned.decode("utf-16-le")
                if any(c in decoded for c in (",", "\t", ";", "|", "\n", "\r")):
                    return "utf-16-le"
            except UnicodeDecodeError:
                pass

        # Check UTF-16 BE: ASCII characters have even byte null (0x00), odd byte printable
        null_ratio_even = even_bytes.count(0) / len(even_bytes)
        printable_odd = sum(1 for b in odd_bytes if 0x20 <= b <= 0x7E or b in (0x09, 0x0A, 0x0D)) / len(odd_bytes)

        if null_ratio_even >= 0.50 and printable_odd >= 0.50:
            try:
                decoded = aligned.decode("utf-16-be")
                if any(c in decoded for c in (",", "\t", ";", "|", "\n", "\r")):
                    return "utf-16-be"
            except UnicodeDecodeError:
                pass

        return None

    def detect_format(self, file_path: str) -> SupportedFormat:
        if not file_path:
            raise ValueError("UNSUPPORTED_FORMAT: File path is empty or invalid.")

        ext = os.path.splitext(file_path)[1].lower()
        file_exists = os.path.exists(file_path) and os.path.isfile(file_path)
        file_size = os.path.getsize(file_path) if file_exists else 0

        header = b""
        if file_exists and file_size > 0:
            try:
                with open(file_path, "rb") as f:
                    header = f.read(4096)
            except Exception:
                header = b""

        # 1. Content-aware magic byte detection
        if header:
            # Parquet magic bytes: starts with b'PAR1'
            if header.startswith(b"PAR1"):
                return SupportedFormat.PARQUET

            # SQLite magic bytes: starts with b'SQLite format 3\x00'
            if header.startswith(b"SQLite format 3\x00"):
                return SupportedFormat.SQLITE

            # Legacy Excel (.xls): starts with OLE Compound Document signature
            if header.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
                return SupportedFormat.XLS

            # PKZip / Excel (.xlsx): starts with b'PK\x03\x04'
            if header.startswith(b"PK\x03\x04"):
                if ext in (".xlsx", ".xlsm", ".xltx"):
                    return SupportedFormat.XLSX
                # Verify if zip archive contains Excel workbook XML
                try:
                    with zipfile.ZipFile(file_path, "r") as zf:
                        namelist = zf.namelist()
                        if "xl/workbook.xml" in namelist or any(n.startswith("xl/") for n in namelist):
                            return SupportedFormat.XLSX
                except Exception:
                    pass
                raise ValueError("UNSUPPORTED_FORMAT: Cannot determine supported tabular data format (ZIP archive is not an Excel workbook)")

            # Explicit rejection of known non-tabular binary signatures
            if (
                header.startswith(b"MZ")  # Windows PE / Executable
                or header.startswith(b"\x7fELF")  # Linux ELF Executable
                or header.startswith(b"%PDF")  # PDF Document
                or header.startswith(b"\x89PNG\r\n\x1a\n")  # PNG Image
                or header.startswith(b"GIF8")  # GIF Image
                or header.startswith(b"\xff\xd8\xff")  # JPEG Image
                or header.startswith(b"7z\xbc\xaf\x27\x1c")  # 7-Zip Archive
                or header.startswith(b"Rar!\x1a\x07")  # RAR Archive
            ):
                raise ValueError(
                    f"UNSUPPORTED_FORMAT: Cannot determine supported tabular data format (detected unsupported binary signature in '{os.path.basename(file_path)}')"
                )

            # UTF BOM signatures
            if header.startswith(b"\xef\xbb\xbf"):  # UTF-8 BOM
                if ext in (".json", ".jsonl"):
                    return SupportedFormat.JSON
                return SupportedFormat.CSV

            if header.startswith(b"\xff\xfe") or header.startswith(b"\xfe\xff"):  # UTF-16 LE / BE BOM
                if ext in (".json", ".jsonl"):
                    return SupportedFormat.JSON
                return SupportedFormat.CSV

            # JSON detection by content if extension is .json or JSON root
            if ext in (".json", ".jsonl"):
                return SupportedFormat.JSON
            stripped_header = header.strip()
            if stripped_header.startswith((b"{", b"[")) and ext in (".json", ".jsonl", ".js"):
                return SupportedFormat.JSON

            # Null byte check for CSV / text formats
            if b"\x00" in header:
                utf16_enc = self._detect_utf16_encoding(header)
                if utf16_enc:
                    return SupportedFormat.CSV
                # Null bytes present without valid UTF-16 -> corrupt or unsupported binary file
                if ext in (".parquet", ".pq"):
                    return SupportedFormat.PARQUET
                raise ValueError(
                    f"UNSUPPORTED_FORMAT: Cannot determine supported tabular data format (detected binary data with null bytes in '{os.path.basename(file_path)}')"
                )

        # 2. Extension-based mapping for empty files, files not yet on disk, or text files without binary markers
        if ext in (".csv", ".tsv", ".txt", ".tab"):
            return SupportedFormat.CSV
        elif ext in (".xlsx", ".xlsm"):
            return SupportedFormat.XLSX
        elif ext == ".xls":
            return SupportedFormat.XLS
        elif ext in (".json", ".jsonl"):
            return SupportedFormat.JSON
        elif ext in (".parquet", ".pq"):
            return SupportedFormat.PARQUET
        elif ext in (".sqlite", ".db", ".sqlite3"):
            return SupportedFormat.SQLITE
        elif ext in (".duckdb", ".ddb"):
            return SupportedFormat.DUCKDB
        else:
            raise ValueError(
                f"UNSUPPORTED_FORMAT: Cannot determine supported tabular data format for extension '{ext}' in '{os.path.basename(file_path)}'"
            )

    def get_excel_sheets(self, file_path: str) -> List[str]:
        """Discovers all worksheet names in an Excel workbook (.xlsx or .xls) without full dataset loading."""
        if not os.path.exists(file_path):
            return []
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == '.xlsx':
                import openpyxl
                wb = openpyxl.load_workbook(file_path, read_only=True)
                sheets = list(wb.sheetnames)
                wb.close()
                return sheets
            elif ext == '.xls':
                import xlrd
                wb = xlrd.open_workbook(file_path, on_demand=True)
                return list(wb.sheet_names())
        except Exception:
            return []
        return []

    def compute_file_hash(self, file_path: str) -> str:
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except Exception:
            return ""

    def load(self, file_path: str, sheet_name: Optional[str] = None, table_name: Optional[str] = None) -> Tuple[Optional[pd.DataFrame], DataLoadResult]:
        result = DataLoadResult(success=False, format=SupportedFormat.CSV, file_path=file_path)
        try:
            if not os.path.exists(file_path):
                result.error = f"File not found: {file_path}"
                return None, result

            result.file_size_bytes = os.path.getsize(file_path)
            result.file_hash = self.compute_file_hash(file_path)

            try:
                result.format = self.detect_format(file_path)
            except ValueError as e:
                result.error = str(e)
                return None, result

            if result.file_size_bytes == 0:
                result.error = "CORRUPT_OR_EMPTY_FILE: File is empty (0 bytes). Cannot load an empty dataset."
                return None, result

            ext = os.path.splitext(file_path)[1].lower()
            expected_formats_for_ext = {
                ".csv": [SupportedFormat.CSV],
                ".tsv": [SupportedFormat.CSV],
                ".txt": [SupportedFormat.CSV],
                ".xlsx": [SupportedFormat.XLSX],
                ".xls": [SupportedFormat.XLS],
                ".json": [SupportedFormat.JSON],
                ".parquet": [SupportedFormat.PARQUET],
                ".pq": [SupportedFormat.PARQUET],
                ".sqlite": [SupportedFormat.SQLITE],
                ".db": [SupportedFormat.SQLITE],
                ".sqlite3": [SupportedFormat.SQLITE],
                ".duckdb": [SupportedFormat.DUCKDB],
                ".ddb": [SupportedFormat.DUCKDB],
            }
            if ext in expected_formats_for_ext and result.format not in expected_formats_for_ext[ext]:
                result.warnings.append(
                    f"Format mismatch detected: file extension '{ext}' does not match detected content format '{result.format.value}'."
                )

            df = None
            if result.format == SupportedFormat.CSV:
                df, enc, warns, err = self._load_csv(file_path)
                result.encoding = enc
                result.warnings.extend(warns)
                if err: result.error = err
            elif result.format in [SupportedFormat.XLSX, SupportedFormat.XLS]:
                df, warns, err, loaded_sheet, sheets = self._load_excel(file_path, sheet_name)
                result.warnings.extend(warns)
                result.sheet_name = loaded_sheet
                result.available_sheets = sheets
                if err: result.error = err
            elif result.format == SupportedFormat.JSON:
                df, warns, err = self._load_json(file_path)
                result.warnings.extend(warns)
                if err: result.error = err
            elif result.format == SupportedFormat.PARQUET:
                df, warns, err = self._load_parquet(file_path)
                result.warnings.extend(warns)
                if err: result.error = err
            elif result.format == SupportedFormat.SQLITE:
                df, warns, err = self._load_sqlite(file_path, table_name)
                result.warnings.extend(warns)
                if err: result.error = err
            elif result.format == SupportedFormat.DUCKDB:
                df, warns, err = self._load_duckdb(file_path, table_name)
                result.warnings.extend(warns)
                if err: result.error = err

            if df is not None:
                result.success = True
                result.row_count = len(df)
                result.column_count = len(df.columns)
            else:
                if not result.error:
                    result.error = "Failed to load data, dataframe is None."
            
            return df, result
        except Exception as e:
            result.error = str(e)
            return None, result

    def _load_csv(self, file_path: str) -> Tuple[Optional[pd.DataFrame], Optional[str], List[str], Optional[str]]:
        warnings = []
        try:
            with open(file_path, 'rb') as f:
                header_sample = f.read(4096)
        except Exception as e:
            return None, None, warnings, f"CORRUPT_OR_EMPTY_FILE: Failed reading file: {e}"

        utf16_enc = None
        if b'\x00' in header_sample:
            # Check if this is valid UTF-16 LE or UTF-16 BE text before rejecting
            utf16_enc = self._detect_utf16_encoding(header_sample)
            if not utf16_enc:
                return None, None, warnings, "CORRUPT_OR_EMPTY_FILE: Detected binary data in CSV file (null bytes). File is not a valid text CSV."

        if utf16_enc:
            encodings = [utf16_enc, 'utf-16', 'utf-16-le', 'utf-16-be']
        else:
            encodings = ['utf-8', 'utf-8-sig', 'utf-16', 'utf-16-le', 'utf-16-be', 'latin-1', 'cp1252']

        for enc in encodings:
            try:
                df = pd.read_csv(file_path, encoding=enc)
                if len(df.columns) == 1 and len(df) > 0:
                    first_col = str(df.columns[0])
                    if ';' in first_col or '\t' in first_col or '|' in first_col:
                        try:
                            df_sniff = pd.read_csv(file_path, sep=None, engine='python', encoding=enc)
                            if len(df_sniff.columns) > 1:
                                df_sniff.columns = [str(c).lstrip('\ufeff') for c in df_sniff.columns]
                                warnings.append("Auto-detected non-comma CSV delimiter.")
                                return df_sniff, enc, warnings, None
                        except Exception:
                            pass
                df.columns = [str(c).lstrip('\ufeff') for c in df.columns]
                return df, enc, warnings, None
            except UnicodeDecodeError:
                continue
            except Exception as e:
                try:
                    df = pd.read_csv(file_path, sep=None, engine='python', encoding=enc)
                    df.columns = [str(c).lstrip('\ufeff') for c in df.columns]
                    warnings.append(f"Loaded with python CSV parser engine due to: {e}")
                    return df, enc, warnings, None
                except Exception:
                    pass
                return None, None, warnings, str(e)
        return None, None, warnings, "Failed to decode CSV with common encodings."

    def _load_excel(self, file_path: str, sheet_name: Optional[str]) -> Tuple[Optional[pd.DataFrame], List[str], Optional[str], Optional[str], List[str]]:
        warnings = []
        sheets = self.get_excel_sheets(file_path)
        ext = os.path.splitext(file_path)[1].lower()
        engine = 'openpyxl' if ext == '.xlsx' else 'xlrd'

        target_sheet = sheet_name
        if not target_sheet and sheets:
            target_sheet = sheets[0]

        if sheets and target_sheet and target_sheet not in sheets:
            return None, warnings, f"Sheet '{target_sheet}' not found in workbook. Available sheets: {sheets}", None, sheets

        try:
            if target_sheet:
                df = pd.read_excel(file_path, sheet_name=target_sheet, engine=engine)
            else:
                df = pd.read_excel(file_path, engine=engine)
                if hasattr(df, 'name'):
                    target_sheet = df.name

            if df is not None and df.empty:
                warnings.append(f"Sheet '{target_sheet}' is empty.")

            return df, warnings, None, target_sheet, sheets
        except Exception as e:
            return None, warnings, str(e), target_sheet, sheets

    def _load_json(self, file_path: str) -> Tuple[Optional[pd.DataFrame], List[str], Optional[str]]:
        warnings = []
        try:
            df = pd.read_json(file_path)
            return df, warnings, None
        except Exception:
            try:
                df = pd.read_json(file_path, lines=True)
                return df, warnings, None
            except Exception as e:
                return None, warnings, str(e)

    def _load_parquet(self, file_path: str) -> Tuple[Optional[pd.DataFrame], List[str], Optional[str]]:
        warnings = []
        try:
            df = pd.read_parquet(file_path)
            return df, warnings, None
        except Exception as e:
            return None, warnings, f"CORRUPT_OR_EMPTY_FILE: Parquet parsing failed: {e}"

    def _load_sqlite(self, file_path: str, table_name: Optional[str]) -> Tuple[Optional[pd.DataFrame], List[str], Optional[str]]:
        warnings = []
        try:
            conn = sqlite3.connect(file_path)
            if not table_name:
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
                tables = cursor.fetchall()
                if not tables:
                    return None, warnings, "No tables found in SQLite database."
                table_name = tables[0][0]
                warnings.append(f"No table_name provided, loaded first table: {table_name}")
            df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
            conn.close()
            return df, warnings, None
        except Exception as e:
            return None, warnings, str(e)

    def _load_duckdb(self, file_path: str, table_name: Optional[str]) -> Tuple[Optional[pd.DataFrame], List[str], Optional[str]]:
        warnings = []
        try:
            conn = duckdb.connect(file_path)
            if not table_name:
                tables = conn.execute("SHOW TABLES").fetchall()
                if not tables:
                    return None, warnings, "No tables found in DuckDB database."
                table_name = tables[0][0]
                warnings.append(f"No table_name provided, loaded first table: {table_name}")
            df = conn.execute(f"SELECT * FROM {table_name}").df()
            conn.close()
            return df, warnings, None
        except Exception as e:
            return None, warnings, str(e)

dataset_loader = DatasetLoader()
