---
phase: 9
plan: 1
wave: 1
depends_on: []
gap_closure: false
---

# Plan 9.1: Core PII Scanner & Reversible Tokenization Vault

## Objective
Implement the enterprise data governance core for DataPilot OS (`backend/governance/pii_sanitizer.py`). This module provides high-throughput, algorithmic, and regex-based scanning for sensitive personally identifiable information (PII) including credit cards (with Luhn checksum validation), Indian PAN cards, Aadhaar numbers (with Verhoeff checksum algorithm validation), US Social Security Numbers (SSN), email addresses, international and domestic phone numbers, and IPv4/IPv6 addresses. It includes a thread-safe, reversible tokenization vault that replaces sensitive values with typed tokens (e.g. `PII_EMAIL_0001`, `PII_PAN_0001`) before data touches LLM prompts, a secure de-tokenization engine for authorized local viewing of final reports, and a tamper-evident audit ledger that logs tokenization events without leaking raw secrets. The implementation is verified with a comprehensive unit test suite (`tests/test_pii_sanitizer.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 2: Enterprise Data Governance & PII Sanitizer)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 9: Enterprise Data Governance & Automated PII Sanitization)
- [backend/ds_engine/execution_receipt.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/ds_engine/execution_receipt.py) (Cryptographic verification models & receipt architecture)
- [backend/persistence/provenance_store.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/persistence/provenance_store.py) (Audit event persistence patterns)

## Tasks

<task type="auto">
  <name>Implement Algorithmic PII Pattern Matcher and High-Performance Scanner Engine</name>
  <files>
    backend/governance/pii_sanitizer.py
  </files>
  <action>
    Create `backend/governance/pii_sanitizer.py` implementing high-performance regex and algorithmic pattern matching for enterprise PII detection.

    Steps:
    1. Define typed enums and detection data models:
       - `PIIType(str, Enum)`: `CREDIT_CARD = "CREDIT_CARD"`, `PAN = "PAN"`, `AADHAAR = "AADHAAR"`, `SSN = "SSN"`, `EMAIL = "EMAIL"`, `PHONE = "PHONE"`, `IP_ADDRESS = "IP_ADDRESS"`.
       - `PIIDetection(BaseModel)`: `entity_type: PIIType`, `raw_value: str`, `start_idx: int`, `end_idx: int`, `confidence: float`, `masked_value: str`, `context_hint: Optional[str] = None`.
       - `ColumnPIIReport(BaseModel)`: `column_name: str`, `detected_types: List[PIIType]`, `pii_ratio: float`, `sample_count: int`, `total_rows: int`, `is_pii_column: bool`.
    2. Implement mathematical & algorithmic validators:
       - `validate_luhn(card_number_str: str) -> bool`: Strips delimiters, verifies 13-19 digit length, executes the standard Luhn modulo 10 checksum algorithm. Rejects strings that fail checksum.
       - `validate_verhoeff(number_str: str) -> bool`: Implements the Verhoeff dihedral group $D_5$ multiplication table checksum for Indian 12-digit Aadhaar validation (ensuring first digit is not 0 or 1).
       - `validate_pan(pan_str: str) -> bool`: Validates Indian Permanent Account Number (10 alphanumeric uppercase characters: 5 uppercase letters, 4 digits, 1 uppercase letter, e.g., `[A-Z]{5}[0-9]{4}[A-Z]`).
       - `validate_ssn(ssn_str: str) -> bool`: Validates US Social Security Numbers (`\d{3}-\d{2}-\d{4}` or 9 consecutive digits), ensuring area number is not `000`, `666`, or `900-999`, group number is not `00`, and serial number is not `0000`.
       - `validate_ip_address(ip_str: str) -> bool`: Validates standard IPv4 octets (0-255 each) and IPv6 address formats.
       - `validate_email(email_str: str) -> bool`: Strict email format validation matching RFC specifications.
       - `validate_phone(phone_str: str) -> bool`: Validates international E.164, North American NANP, and Indian mobile (`+91` / `[6-9]\d{9}`) formats.
    3. Implement `PIIScanner`:
       - Pre-compiled regex patterns for all entity types with boundary-aware matching.
       - `scan_text(text: str) -> List[PIIDetection]`: Finds candidate matches, runs secondary algorithmic validation (Luhn for cards, Verhoeff for Aadhaar, SSN area validation, IP octet boundary validation), generates masked preview (e.g. `****-****-****-1234` or `j***@example.com`), and returns verified detections ordered by start index.
       - `scan_dataframe(df: pd.DataFrame, sample_size: int = 100, threshold: float = 0.20) -> Dict[str, ColumnPIIReport]`: Samples non-null column values, runs `scan_text`, aggregates detection counts, and returns a column-level PII audit report identifying which columns contain sensitive data.

    AVOID: Relying on naive regex alone for credit cards or Aadhaar; algorithmic checksums (Luhn, Verhoeff) are mandatory to prevent false positives on generic order IDs, serials, and timestamps.
    USE: Compiled regexes (`re.compile`) and Python standard library `ipaddress` for clean IP validation.
  </action>
  <verify>
    python -c "from backend.governance.pii_sanitizer import PIIScanner, PIIType, validate_luhn; assert validate_luhn('49927398716'); print('PII Scanner successfully imported and Luhn validator verified')"
  </verify>
  <done>
    `backend/governance/pii_sanitizer.py` provides algorithmic validation and scanning for Credit Cards (Luhn), Aadhaar (Verhoeff), PAN, SSN, Emails, Phones, and IP addresses across raw text and pandas DataFrames.
  </done>
</task>

<task type="auto">
  <name>Implement Reversible Token Vault, De-tokenization Engine, and Cryptographic Audit Ledger</name>
  <files>
    backend/governance/pii_sanitizer.py
  </files>
  <action>
    Add the reversible token vault, detokenization engine, and zero-leak audit ledger to `backend/governance/pii_sanitizer.py`.

    Steps:
    1. Define audit ledger models:
       - `PIIAuditEntry(BaseModel)`: `entry_id: str` (UUIDv4), `timestamp: str` (UTC ISO8601), `entity_type: PIIType`, `token: str`, `masked_preview: str`, `salted_sha256: str`, `field_or_source: Optional[str] = None`, `dataset_id: Optional[str] = None`.
    2. Implement `PIITokenVault`:
       - Internal thread-safe lookup tables: `_token_to_raw: Dict[str, str]`, `_raw_to_token: Dict[str, str]`, `_counters: Dict[PIIType, int]`, and `_audit_log: List[PIIAuditEntry]`.
       - Salt management: securely generates a cryptographic session salt via `secrets.token_hex(16)` so raw hashes cannot be rainbow-table matched across sessions.
       - `get_or_create_token(raw_value: str, entity_type: PIIType, field: Optional[str] = None, dataset_id: Optional[str] = None) -> Tuple[str, PIIAuditEntry]`: Returns an existing token if the raw value was already tokenized in this session (canonical deduplication), or creates a new typed token of format `f"PII_{entity_type.value}_{counter:04d}"` (e.g. `PII_CARD_0001`, `PII_PAN_0001`, `PII_EMAIL_0001`). Appends an audit entry recording only the masked preview and salted SHA-256 hash (never storing plaintext PII in the audit ledger).
       - `tokenize_text(text: str, dataset_id: Optional[str] = None, field: Optional[str] = None) -> Tuple[str, List[PIIAuditEntry]]`: Scans text with `PIIScanner`, replaces detected entities from right-to-left (preserving string indices) with their respective tokens, and returns the sanitized text plus created audit entries.
       - `detokenize_text(tokenized_text: str, authorized: bool = True) -> str`: Scans for tokens matching `\bPII_[A-Z_]+_\d{4}\b`, and replaces tokens with their original raw values if `authorized=True`. If `authorized=False`, raises `PermissionError` or replaces with masked previews (`[PROTECTED PII]`).
       - `tokenize_dataframe(df: pd.DataFrame, target_columns: Optional[List[str]] = None, dataset_id: Optional[str] = None) -> Tuple[pd.DataFrame, List[PIIAuditEntry]]`: Scans and sanitizes targeted or all detected PII columns in a DataFrame, returning a new sanitized DataFrame and the cumulative audit log.
       - `detokenize_dataframe(df: pd.DataFrame, authorized: bool = True) -> pd.DataFrame`: Reverses tokens back to raw values in DataFrame string columns for authorized local reporting.
       - `get_audit_ledger(dataset_id: Optional[str] = None, entity_type: Optional[PIIType] = None) -> List[PIIAuditEntry]`: Returns filtered audit log entries.
       - `clear_vault()`: Safely wipes memory mappings and resets token counters.
    3. Expose singleton instance `pii_vault = PIITokenVault()`.

    AVOID: Storing raw PII in plaintext inside the audit log or debug strings; always use `masked_preview` and `salted_sha256`.
    USE: Thread locks (`threading.Lock`) around token mapping mutations and right-to-left index replacement to avoid slicing collisions.
  </action>
  <verify>
    python -c "from backend.governance.pii_sanitizer import pii_vault, PIIType; tokenized, entries = pii_vault.tokenize_text('User email is test@company.com'); assert 'PII_EMAIL_' in tokenized and 'test@company.com' not in tokenized; detok = pii_vault.detokenize_text(tokenized); assert detok == 'User email is test@company.com'; print('Vault tokenization and detokenization verified')"
  </verify>
  <done>
    `PIITokenVault` safely performs reversible tokenization and authorized detokenization for text and DataFrames while logging non-sensitive audit records.
  </done>
</task>

<task type="auto">
  <name>Author Comprehensive Unit Test Suite for PII Scanner, Tokenization, and Adversarial Injections</name>
  <files>
    tests/test_pii_sanitizer.py
  </files>
  <action>
    Create a comprehensive pytest test suite in `tests/test_pii_sanitizer.py` verifying detection accuracy, mathematical checksums, tokenization roundtrips, and adversarial boundary resistance.

    Steps:
    1. Test mathematical and algorithmic validators:
       - `test_luhn_credit_card_valid_and_invalid`: Tests valid Visa, Mastercard, and Amex numbers, and verifies that altering any single digit causes `validate_luhn` to return `False`.
       - `test_verhoeff_aadhaar_validation`: Tests valid 12-digit Aadhaar formats and verifies rejection of invalid checksums and invalid starting digits (0, 1).
       - `test_pan_validation`: Tests valid uppercase 10-char PAN structures (`ABCDE1234F`) and invalid variations (too short, wrong character placements).
       - `test_ssn_validation`: Tests valid SSN formats (`123-45-6789`) and verifies rejection of reserved area numbers (`000`, `666`, `900+`).
       - `test_email_and_phone_and_ip_validators`: Tests valid and malformed email, phone, and IP addresses (e.g. `256.100.0.1` rejected).
    2. Test text tokenization and detokenization:
       - `test_mixed_text_sanitization`: Scans a paragraph containing multiple PII types (email, credit card, PAN, phone), verifies all raw values are replaced by corresponding `PII_*` tokens, and detokenization recovers the exact original text.
       - `test_token_deduplication`: Verifies that repeating the same email or card in a document produces the identical token identifier.
    3. Test DataFrame sanitization:
       - `test_dataframe_pii_column_detection_and_tokenization`: Creates synthetic DataFrame with `customer_name`, `email`, `pan_number`, and `balance`, tests `scan_dataframe`, runs `tokenize_dataframe`, asserts PII columns are fully sanitized, and asserts numeric `balance` is unmodified.
    4. Test security and audit ledger:
       - `test_audit_ledger_no_plaintext_leak`: Inspects `PIIAuditEntry` objects to guarantee `raw_value` is never stored, only salted SHA-256 and masked preview.
       - `test_unauthorized_detokenization_blocked`: Asserts calling `detokenize_text(..., authorized=False)` blocks access or raises `PermissionError`.
    5. Test adversarial boundary cases:
       - `test_adversarial_order_numbers_not_flagged_as_cards`: Asserts 16-digit order IDs failing Luhn algorithm are NOT falsely tokenized as credit cards.
       - `test_adversarial_whitespace_and_punctuation`: Tests PII surrounded by punctuation, quotes, brackets, and newlines.
       - `test_adversarial_empty_and_null_inputs`: Tests empty strings, null series, and non-string column values.

    AVOID: Mocking the validators; test with real algorithmic checksums and randomized synthetic data.
    USE: Pytest parameterization and clean test setup/teardown (`pii_vault.clear_vault()`).
  </action>
  <verify>
    pytest tests/test_pii_sanitizer.py -v
  </verify>
  <done>
    `tests/test_pii_sanitizer.py` passes 100% of tests with zero skips and zero failures.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `backend/governance/pii_sanitizer.py` exists with complete pattern scanner and algorithmic validators (Luhn, Verhoeff, PAN, SSN, Email, Phone, IP).
- [ ] Reversible `PIITokenVault` generates typed tokens (`PII_CARD_0001`, `PII_PAN_0001`, `PII_EMAIL_0001`, etc.) and restores original text only for authorized callers.
- [ ] Audit ledger records salted SHA-256 hashes and masked previews, with zero plaintext PII leaks.
- [ ] DataFrame scanning and column-level PII profiling accurately identify sensitive columns.
- [ ] `tests/test_pii_sanitizer.py` passes all unit and adversarial test cases.

## Success Criteria
- [ ] All 3 tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in existing test suite
