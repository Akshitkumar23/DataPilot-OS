"""
DataPilot OS — Enterprise Data Governance & Automated PII Sanitization.
Pillar 2: Enterprise Data Governance & PII Sanitizer.

Provides high-throughput algorithmic and regex-based scanning for sensitive personally
identifiable information (PII) including Credit Cards (with Luhn checksum validation),
Indian PAN cards, Indian Aadhaar numbers (with Verhoeff checksum algorithm validation),
US Social Security Numbers (SSN), email addresses, international/domestic phone numbers,
and IPv4/IPv6 addresses.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import re
import secrets
import threading
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class PIIType(str, Enum):
    """Supported Personally Identifiable Information (PII) entity types."""
    CREDIT_CARD = "CREDIT_CARD"
    PAN = "PAN"
    AADHAAR = "AADHAAR"
    SSN = "SSN"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    IP_ADDRESS = "IP_ADDRESS"


class PIIDetection(BaseModel):
    """Detection record for an identified PII entity within text."""
    entity_type: PIIType
    raw_value: str
    start_idx: int
    end_idx: int
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    masked_value: str
    context_hint: Optional[str] = None


class ColumnPIIReport(BaseModel):
    """Column-level PII audit report derived from DataFrame scanning."""
    column_name: str
    detected_types: List[PIIType]
    pii_ratio: float = Field(ge=0.0, le=1.0)
    sample_count: int = Field(ge=0)
    total_rows: int = Field(ge=0)
    is_pii_column: bool


# ==============================================================================
# Algorithmic & Mathematical Checksum Validators
# ==============================================================================

def validate_luhn(card_number_str: str) -> bool:
    """
    Validate number using the Luhn modulo 10 checksum algorithm.
    Strips delimiters and verifies valid numeric sequence (between 8 and 19 digits).
    """
    if not isinstance(card_number_str, str):
        return False
    cleaned = re.sub(r"[\s\-\.]", "", card_number_str)
    if not cleaned.isdigit() or not (8 <= len(cleaned) <= 19):
        return False

    total = 0
    for i, ch in enumerate(reversed(cleaned)):
        digit = int(ch)
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


# Verhoeff dihedral group D_5 tables for Indian Aadhaar 12-digit validation
_VERHOEFF_D: List[List[int]] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]

_VERHOEFF_P: List[List[int]] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]

_VERHOEFF_INV: List[int] = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def generate_verhoeff_check_digit(number_str: str) -> str:
    """Compute the Verhoeff check digit for a numeric sequence."""
    cleaned = re.sub(r"[\s\-\.]", "", str(number_str))
    c = 0
    for i, item in enumerate(reversed(cleaned)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(item)]]
    return str(_VERHOEFF_INV[c])


def validate_verhoeff(number_str: str) -> bool:
    """
    Validate Indian Aadhaar number using the Verhoeff checksum algorithm.
    Ensures 12-digit length and first digit not 0 or 1.
    """
    if not isinstance(number_str, str):
        return False
    cleaned = re.sub(r"[\s\-\.]", "", number_str)
    if not cleaned.isdigit() or len(cleaned) != 12:
        return False
    # Aadhaar cannot start with 0 or 1
    if cleaned[0] in ("0", "1"):
        return False
    c = 0
    for i, item in enumerate(reversed(cleaned)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(item)]]
    return c == 0


_PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")


def validate_pan(pan_str: str) -> bool:
    """
    Validate Indian Permanent Account Number (10 alphanumeric uppercase characters:
    5 uppercase letters, 4 digits, 1 uppercase letter, e.g. [A-Z]{5}[0-9]{4}[A-Z]).
    """
    if not isinstance(pan_str, str):
        return False
    cleaned = pan_str.strip().upper()
    if len(cleaned) != 10:
        return False
    return bool(_PAN_REGEX.match(cleaned))


_SSN_PATTERN = re.compile(r"^(?:\d{3}-\d{2}-\d{4}|\d{3}\s\d{2}\s\d{4}|\d{9})$")


def validate_ssn(ssn_str: str) -> bool:
    """
    Validate US Social Security Number format and reserved area/group/serial constraints.
    Format must be 9 digits: either DDD-DD-DDDD, DDD DD DDDD, or DDDDDDDDD.
    """
    if not isinstance(ssn_str, str):
        return False
    trimmed = ssn_str.strip()
    if not _SSN_PATTERN.match(trimmed):
        return False
    cleaned = re.sub(r"[\s\-]", "", trimmed)
    area = cleaned[:3]
    group = cleaned[3:5]
    serial = cleaned[5:9]

    # Area cannot be 000, 666, or 900-999
    if area == "000" or area == "666" or 900 <= int(area) <= 999:
        return False
    # Group number cannot be 00
    if group == "00":
        return False
    # Serial number cannot be 0000
    if serial == "0000":
        return False
    return True


def validate_ip_address(ip_str: str) -> bool:
    """Validate standard IPv4 octets (0-255 each) and IPv6 address formats."""
    if not isinstance(ip_str, str):
        return False
    cleaned = ip_str.strip()
    if not cleaned:
        return False
    if "." in cleaned:
        parts = cleaned.split(".")
        if len(parts) != 4:
            return False
        for p in parts:
            if not p.isdigit() or (len(p) > 1 and p.startswith("0")):
                return False
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


_EMAIL_REGEX = re.compile(
    r"^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+$"
)


def validate_email(email_str: str) -> bool:
    """Strict email format validation matching RFC specifications."""
    if not isinstance(email_str, str):
        return False
    cleaned = email_str.strip()
    if len(cleaned) < 5 or len(cleaned) > 254:
        return False
    if "@" not in cleaned:
        return False
    parts = cleaned.split("@")
    if len(parts) != 2:
        return False
    local_part, domain_part = parts
    if not local_part or len(local_part) > 64:
        return False
    if not domain_part or ".." in domain_part:
        return False
    domain_labels = domain_part.split(".")
    if len(domain_labels) < 2 or len(domain_labels[-1]) < 2 or not domain_labels[-1].isalpha():
        return False
    return bool(_EMAIL_REGEX.match(cleaned))


def validate_phone(phone_str: str) -> bool:
    """
    Validate telephone numbers (International E.164, North American NANP, Indian mobile).
    """
    if not isinstance(phone_str, str):
        return False
    cleaned = phone_str.strip()
    if not cleaned:
        return False
    digits = re.sub(r"\D", "", cleaned)
    if len(digits) < 10 or len(digits) > 15:
        return False
    # Avoid uniform false-positive sequences (e.g. 0000000000, 9999999999)
    if len(set(digits)) <= 1:
        return False

    # Indian mobile: 10 digits starting with 6-9, or with 0 or 91 prefix
    if len(digits) == 10 and digits[0] in "6789":
        return True
    if len(digits) == 11 and digits.startswith("0") and digits[1] in "6789":
        return True
    if len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
        return True

    # North American NANP (10 digits, area code 2-9, exchange 2-9)
    if len(digits) == 10:
        if digits[0] in "23456789" and digits[3] in "23456789":
            return True
    elif len(digits) == 11 and digits.startswith("1"):
        if digits[1] in "23456789" and digits[4] in "23456789":
            return True

    # International E.164: must start with '+' or '00'
    if cleaned.startswith("+") or cleaned.startswith("00"):
        return 10 <= len(digits) <= 15
    return False


def mask_pii_value(val: str, entity_type: PIIType) -> str:
    """Generate a masked preview string for sensitive PII values."""
    s = str(val).strip()
    if entity_type == PIIType.CREDIT_CARD:
        digits = re.sub(r"\D", "", s)
        last4 = digits[-4:] if len(digits) >= 4 else digits
        return f"****-****-****-{last4}"
    elif entity_type == PIIType.EMAIL:
        if "@" in s:
            user, domain = s.split("@", 1)
            prefix = user[0] if user else ""
            return f"{prefix}***@{domain}"
        return "***@***"
    elif entity_type == PIIType.AADHAAR:
        digits = re.sub(r"\D", "", s)
        last4 = digits[-4:] if len(digits) >= 4 else digits
        return f"****-****-{last4}"
    elif entity_type == PIIType.PAN:
        if len(s) >= 4:
            return f"{s[:2]}****{s[-2:]}"
        return "******"
    elif entity_type == PIIType.SSN:
        digits = re.sub(r"\D", "", s)
        last4 = digits[-4:] if len(digits) >= 4 else digits
        return f"***-**-{last4}"
    elif entity_type == PIIType.PHONE:
        digits = re.sub(r"\D", "", s)
        last4 = digits[-4:] if len(digits) >= 4 else digits
        return f"+***-***-{last4}"
    elif entity_type == PIIType.IP_ADDRESS:
        if ":" in s:
            return "****:****:****:****"
        parts = s.split(".")
        if len(parts) == 4:
            return f"{parts[0]}.{parts[1]}.***.***"
        return "***.***.***.***"
    return "********"


# ==============================================================================
# High-Performance Scanner Engine
# ==============================================================================

class PIIScanner:
    """
    High-performance, boundary-aware scanner for sensitive PII detection.
    Combines pre-compiled regex candidate matching with algorithmic checksum validation.
    """

    # Compiled candidate patterns
    _RE_EMAIL = re.compile(
        r"(?i)\b[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b"
    )
    _RE_PAN = re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b")
    _RE_SSN = re.compile(r"\b\d{3}[ -]\d{2}[ -]\d{4}\b")
    _RE_AADHAAR = re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")
    # Credit cards: 13-19 digits, possibly separated by spaces or hyphens
    _RE_CARD = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
    _RE_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    _RE_PHONE = re.compile(
        r"(?:\+?\d{1,3}[ -.]?)?\(?\d{3}\)?[ -.]?\d{3}[ -.]?\d{4}\b|(?:\+91[ -]?)?[6-9]\d{9}\b|\+[1-9]\d{9,14}\b"
    )

    # Resolution priority: specific checksummed IDs > structured tokens > loose patterns
    _TYPE_PRIORITY: Dict[PIIType, int] = {
        PIIType.CREDIT_CARD: 100,
        PIIType.AADHAAR: 90,
        PIIType.PAN: 80,
        PIIType.SSN: 70,
        PIIType.EMAIL: 60,
        PIIType.IP_ADDRESS: 50,
        PIIType.PHONE: 40,
    }

    @classmethod
    def scan_text(cls, text: str) -> List[PIIDetection]:
        """
        Scan text for all supported PII entities with secondary algorithmic validation.
        Resolves boundary collisions and returns detections ordered by start index.
        """
        if not text or not isinstance(text, str):
            return []

        candidates: List[PIIDetection] = []

        # 1. Emails
        for match in cls._RE_EMAIL.finditer(text):
            raw = match.group()
            if validate_email(raw):
                candidates.append(
                    PIIDetection(
                        entity_type=PIIType.EMAIL,
                        raw_value=raw,
                        start_idx=match.start(),
                        end_idx=match.end(),
                        confidence=0.99,
                        masked_value=mask_pii_value(raw, PIIType.EMAIL),
                    )
                )

        # 2. PAN
        for match in cls._RE_PAN.finditer(text):
            raw = match.group()
            if validate_pan(raw):
                candidates.append(
                    PIIDetection(
                        entity_type=PIIType.PAN,
                        raw_value=raw,
                        start_idx=match.start(),
                        end_idx=match.end(),
                        confidence=0.95,
                        masked_value=mask_pii_value(raw, PIIType.PAN),
                    )
                )

        # 3. Aadhaar
        for match in cls._RE_AADHAAR.finditer(text):
            raw = match.group()
            if validate_verhoeff(raw):
                candidates.append(
                    PIIDetection(
                        entity_type=PIIType.AADHAAR,
                        raw_value=raw,
                        start_idx=match.start(),
                        end_idx=match.end(),
                        confidence=0.98,
                        masked_value=mask_pii_value(raw, PIIType.AADHAAR),
                    )
                )

        # 4. Credit Cards (validated with Luhn checksum)
        for match in cls._RE_CARD.finditer(text):
            raw = match.group()
            if validate_luhn(raw):
                candidates.append(
                    PIIDetection(
                        entity_type=PIIType.CREDIT_CARD,
                        raw_value=raw,
                        start_idx=match.start(),
                        end_idx=match.end(),
                        confidence=0.99,
                        masked_value=mask_pii_value(raw, PIIType.CREDIT_CARD),
                    )
                )

        # 5. SSN
        for match in cls._RE_SSN.finditer(text):
            raw = match.group()
            if validate_ssn(raw):
                candidates.append(
                    PIIDetection(
                        entity_type=PIIType.SSN,
                        raw_value=raw,
                        start_idx=match.start(),
                        end_idx=match.end(),
                        confidence=0.95,
                        masked_value=mask_pii_value(raw, PIIType.SSN),
                    )
                )

        # 6. IP Addresses
        for match in cls._RE_IP.finditer(text):
            raw = match.group()
            if validate_ip_address(raw):
                candidates.append(
                    PIIDetection(
                        entity_type=PIIType.IP_ADDRESS,
                        raw_value=raw,
                        start_idx=match.start(),
                        end_idx=match.end(),
                        confidence=0.90,
                        masked_value=mask_pii_value(raw, PIIType.IP_ADDRESS),
                    )
                )

        # 7. Phone Numbers
        for match in cls._RE_PHONE.finditer(text):
            raw = match.group()
            if validate_phone(raw):
                candidates.append(
                    PIIDetection(
                        entity_type=PIIType.PHONE,
                        raw_value=raw,
                        start_idx=match.start(),
                        end_idx=match.end(),
                        confidence=0.85,
                        masked_value=mask_pii_value(raw, PIIType.PHONE),
                    )
                )

        if not candidates:
            return []

        # Sort candidates by start_idx ascending, and priority descending
        candidates.sort(
            key=lambda c: (c.start_idx, -cls._TYPE_PRIORITY.get(c.entity_type, 0), -(c.end_idx - c.start_idx))
        )

        # Deconflict overlapping spans (higher priority entity wins)
        resolved: List[PIIDetection] = []
        for cand in candidates:
            if not resolved:
                resolved.append(cand)
                continue

            last = resolved[-1]
            # Check overlap
            if cand.start_idx < last.end_idx:
                # Overlap detected: compare priorities
                last_prio = cls._TYPE_PRIORITY.get(last.entity_type, 0)
                cand_prio = cls._TYPE_PRIORITY.get(cand.entity_type, 0)
                if cand_prio > last_prio:
                    resolved[-1] = cand
                # If equal or less, retain existing
            else:
                resolved.append(cand)

        return resolved

    @classmethod
    def scan_dataframe(
        cls,
        df: pd.DataFrame,
        sample_size: int = 100,
        threshold: float = 0.20,
    ) -> Dict[str, ColumnPIIReport]:
        """
        Sample non-null column values, scan for PII, and generate column-level audit reports.
        """
        reports: Dict[str, ColumnPIIReport] = {}
        total_rows = len(df)

        for col in df.columns:
            series = df[col].dropna()
            total_non_null = len(series)
            if total_non_null == 0:
                reports[str(col)] = ColumnPIIReport(
                    column_name=str(col),
                    detected_types=[],
                    pii_ratio=0.0,
                    sample_count=0,
                    total_rows=total_rows,
                    is_pii_column=False,
                )
                continue

            sample_count = min(sample_size, total_non_null)
            sampled = series.sample(n=sample_count, random_state=42) if total_non_null > sample_count else series

            detected_types_set: Set[PIIType] = set()
            rows_with_pii = 0

            for val in sampled:
                val_str = str(val).strip()
                if not val_str:
                    continue
                detections = cls.scan_text(val_str)
                if detections:
                    rows_with_pii += 1
                    for d in detections:
                        detected_types_set.add(d.entity_type)

            pii_ratio = round(rows_with_pii / sample_count, 4) if sample_count > 0 else 0.0
            is_pii = pii_ratio >= threshold

            reports[str(col)] = ColumnPIIReport(
                column_name=str(col),
                detected_types=sorted(list(detected_types_set), key=lambda t: t.value),
                pii_ratio=pii_ratio,
                sample_count=sample_count,
                total_rows=total_rows,
                is_pii_column=is_pii,
            )

        return reports


# ==============================================================================
# Reversible Token Vault, De-tokenization Engine & Zero-Leak Audit Ledger
# ==============================================================================

class PIIAuditEntry(BaseModel):
    """
    Tamper-evident audit ledger entry for tokenization events.
    Never stores plaintext secrets—preserves only masked preview and salted SHA-256 hash.
    """
    entry_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    entity_type: PIIType
    token: str
    masked_preview: str
    salted_sha256: str
    field_or_source: Optional[str] = None
    dataset_id: Optional[str] = None


class PIITokenVault:
    """
    Thread-safe reversible pseudonymization token vault and detokenization engine.
    Maps sensitive PII to typed tokens (e.g. PII_EMAIL_0001, PII_PAN_0001) before
    data touches LLM prompts, while allowing authorized detokenization for local presentation.
    """

    _TOKEN_RE = re.compile(r"\bPII_[A-Z_]+_\d{4}\b")

    def __init__(self, scanner: Optional[PIIScanner] = None) -> None:
        self._scanner = scanner or PIIScanner()
        self._lock = threading.Lock()
        self._token_to_raw: Dict[str, str] = {}
        self._raw_to_token: Dict[str, str] = {}
        self._counters: Dict[PIIType, int] = {}
        self._audit_log: List[PIIAuditEntry] = []
        self._session_salt: str = secrets.token_hex(16)

    def get_or_create_token(
        self,
        raw_value: str,
        entity_type: PIIType,
        field: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> Tuple[str, PIIAuditEntry]:
        """
        Retrieve existing token or create a new typed pseudonym token for a raw PII value.
        Logs an audit record containing salted hash and masked preview without leaking raw value.
        """
        with self._lock:
            salted_hash = hashlib.sha256(f"{self._session_salt}:{raw_value}".encode("utf-8")).hexdigest()
            masked = mask_pii_value(raw_value, entity_type)

            if raw_value in self._raw_to_token:
                token = self._raw_to_token[raw_value]
                entry = PIIAuditEntry(
                    entity_type=entity_type,
                    token=token,
                    masked_preview=masked,
                    salted_sha256=salted_hash,
                    field_or_source=field,
                    dataset_id=dataset_id,
                )
                self._audit_log.append(entry)
                return token, entry

            current_count = self._counters.get(entity_type, 0) + 1
            self._counters[entity_type] = current_count
            token = f"PII_{entity_type.value}_{current_count:04d}"

            self._token_to_raw[token] = raw_value
            self._raw_to_token[raw_value] = token

            entry = PIIAuditEntry(
                entity_type=entity_type,
                token=token,
                masked_preview=masked,
                salted_sha256=salted_hash,
                field_or_source=field,
                dataset_id=dataset_id,
            )
            self._audit_log.append(entry)
            return token, entry

    def tokenize_text(
        self,
        text: str,
        dataset_id: Optional[str] = None,
        field: Optional[str] = None,
    ) -> Tuple[str, List[PIIAuditEntry]]:
        """
        Scan text for PII and substitute entities with typed tokens.
        Tokens are generated in the forward order of appearance in the text,
        then substituted from right-to-left to preserve character indexing.
        """
        if not text or not isinstance(text, str):
            return text, []

        detections = self._scanner.scan_text(text)
        if not detections:
            return text, []

        tokens: List[str] = []
        entries: List[PIIAuditEntry] = []

        # Allocate tokens in forward chronological order of appearance
        for d in detections:
            token, entry = self.get_or_create_token(
                raw_value=d.raw_value,
                entity_type=d.entity_type,
                field=field,
                dataset_id=dataset_id,
            )
            tokens.append(token)
            entries.append(entry)

        # Substitute right-to-left so slice replacements don't alter earlier indices
        tokenized = text
        for d, tok in zip(reversed(detections), reversed(tokens)):
            tokenized = tokenized[:d.start_idx] + tok + tokenized[d.end_idx:]

        return tokenized, entries

    def detokenize_text(self, tokenized_text: str, authorized: bool = True) -> str:
        """
        Reverse tokens back into raw values for authorized local inspection.
        Raises PermissionError if called by an unauthorized context.
        """
        if not authorized:
            raise PermissionError("Unauthorized access: detokenization requires administrative authorization.")
        if not tokenized_text or not isinstance(tokenized_text, str):
            return tokenized_text

        with self._lock:
            def repl(match: re.Match) -> str:
                tok = match.group(0)
                return self._token_to_raw.get(tok, tok)

            return self._TOKEN_RE.sub(repl, tokenized_text)

    def tokenize_dataframe(
        self,
        df: pd.DataFrame,
        target_columns: Optional[List[str]] = None,
        dataset_id: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, List[PIIAuditEntry]]:
        """
        Sanitize targeted or auto-detected PII columns in a pandas DataFrame.
        Returns a sanitized DataFrame copy and cumulative audit log entries.
        """
        if df.empty:
            return df.copy(), []

        result_df = df.copy()
        if target_columns is None:
            reports = self._scanner.scan_dataframe(df)
            target_columns = [col for col, rep in reports.items() if rep.is_pii_column]

        cumulative_entries: List[PIIAuditEntry] = []
        for col in target_columns:
            if col not in result_df.columns:
                continue

            def sanitize_cell(val: Any) -> Any:
                if pd.isna(val):
                    return val
                val_str = str(val)
                sanitized, entries = self.tokenize_text(val_str, dataset_id=dataset_id, field=str(col))
                cumulative_entries.extend(entries)
                return sanitized

            result_df[col] = result_df[col].map(sanitize_cell)

        return result_df, cumulative_entries

    def detokenize_dataframe(self, df: pd.DataFrame, authorized: bool = True) -> pd.DataFrame:
        """
        Reverse tokens back to raw values in DataFrame string columns for authorized local reporting.
        """
        if not authorized:
            raise PermissionError("Unauthorized access: detokenization requires administrative authorization.")
        if df.empty:
            return df.copy()

        result_df = df.copy()
        for col in result_df.columns:
            if pd.api.types.is_string_dtype(result_df[col]) or pd.api.types.is_object_dtype(result_df[col]):
                result_df[col] = result_df[col].map(
                    lambda val: self.detokenize_text(str(val), authorized=True) if pd.notna(val) else val
                )
        return result_df

    def get_audit_ledger(
        self,
        dataset_id: Optional[str] = None,
        entity_type: Optional[PIIType] = None,
    ) -> List[PIIAuditEntry]:
        """Return a filtered copy of the audit log entries."""
        with self._lock:
            entries = list(self._audit_log)
            if dataset_id is not None:
                entries = [e for e in entries if e.dataset_id == dataset_id]
            if entity_type is not None:
                entries = [e for e in entries if e.entity_type == entity_type]
            return entries

    def clear_vault(self) -> None:
        """Safely clear memory mappings, reset counters, and rotate session salt."""
        with self._lock:
            self._token_to_raw.clear()
            self._raw_to_token.clear()
            self._counters.clear()
            self._audit_log.clear()
            self._session_salt = secrets.token_hex(16)


# Global singleton instance for runtime governance
pii_vault = PIITokenVault()

