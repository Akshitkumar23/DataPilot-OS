"""
Comprehensive Test Suite for PII Scanner, Reversible Token Vault, and Audit Ledger.
Verifies mathematical checksum validators, tokenization/detokenization roundtrips,
tamper-evident audit logging, and adversarial boundary cases.
"""

import concurrent.futures
import pytest
import pandas as pd

from backend.governance.pii_sanitizer import (
    PIIScanner,
    PIIType,
    PIIDetection,
    PIIAuditEntry,
    PIITokenVault,
    pii_vault,
    validate_luhn,
    validate_verhoeff,
    generate_verhoeff_check_digit,
    validate_pan,
    validate_ssn,
    validate_ip_address,
    validate_email,
    validate_phone,
    mask_pii_value,
)


@pytest.fixture(autouse=True)
def clean_vault():
    """Ensure vault state is pristine before and after each test."""
    pii_vault.clear_vault()
    yield
    pii_vault.clear_vault()


# ==============================================================================
# 1. Mathematical and Algorithmic Checksum Tests
# ==============================================================================

def test_luhn_credit_card_valid_and_invalid():
    """Verify Luhn modulo 10 checksum on Visa, Mastercard, Amex, and single-digit mutations."""
    # Valid cards
    valid_visa = "4532015112830366"
    valid_mastercard = "5424180123456789"
    valid_amex = "378282246310005"
    valid_canonical_luhn = "49927398716"

    assert validate_luhn(valid_visa) is True
    assert validate_luhn(valid_mastercard) is True
    assert validate_luhn(valid_amex) is True
    assert validate_luhn(valid_canonical_luhn) is True

    # Cards with delimiters
    assert validate_luhn("4532-0151-1283-0366") is True
    assert validate_luhn("5424 1801 2345 6789") is True

    # Single-digit mutations MUST fail Luhn
    for i in range(len(valid_visa)):
        original_digit = int(valid_visa[i])
        mutated_digit = (original_digit + 1) % 10
        mutated_card = valid_visa[:i] + str(mutated_digit) + valid_visa[i + 1:]
        assert validate_luhn(mutated_card) is False, f"Failed at mutated index {i}"

    # Invalid lengths and non-numeric
    assert validate_luhn("") is False
    assert validate_luhn("12345") is False
    assert validate_luhn("4532015112830366A") is False
    assert validate_luhn(None) is False


def test_verhoeff_aadhaar_validation():
    """Verify Verhoeff dihedral group D_5 checksum for Indian 12-digit Aadhaar."""
    sample_prefix = "23456789012"
    check_digit = generate_verhoeff_check_digit(sample_prefix)
    valid_aadhaar = sample_prefix + check_digit

    assert validate_verhoeff(valid_aadhaar) is True
    assert validate_verhoeff(f"{valid_aadhaar[:4]}-{valid_aadhaar[4:8]}-{valid_aadhaar[8:]}") is True
    assert validate_verhoeff(f"{valid_aadhaar[:4]} {valid_aadhaar[4:8]} {valid_aadhaar[8:]}") is True

    # Rule: Aadhaar cannot start with 0 or 1
    assert validate_verhoeff("034567890124") is False
    assert validate_verhoeff("134567890124") is False

    # Check digit mutation
    wrong_check = str((int(check_digit) + 1) % 10)
    assert validate_verhoeff(sample_prefix + wrong_check) is False

    # Length violations
    assert validate_verhoeff("23456789012") is False  # 11 digits
    assert validate_verhoeff("2345678901234") is False  # 13 digits
    assert validate_verhoeff("23456789012A") is False
    assert validate_verhoeff("") is False
    assert validate_verhoeff(None) is False


def test_pan_validation():
    """Verify Indian PAN uppercase 10-char format ([A-Z]{5}[0-9]{4}[A-Z])."""
    assert validate_pan("ABCDE1234F") is True
    assert validate_pan("BKZPP5678Q") is True
    assert validate_pan("abcde1234f") is True  # Case insensitive normalization

    # Invalid structures
    assert validate_pan("ABCD12345F") is False  # 4 letters, 5 digits
    assert validate_pan("ABCDEF1234") is False  # 6 letters, 4 digits
    assert validate_pan("ABCDE12345") is False  # Last char is digit
    assert validate_pan("12345ABCDE") is False  # Digits first
    assert validate_pan("ABCDE123") is False  # Too short
    assert validate_pan("ABCDE12345F") is False  # Too long
    assert validate_pan("") is False
    assert validate_pan(None) is False


def test_ssn_validation():
    """Verify US Social Security Number format and reserved area/group/serial rules."""
    assert validate_ssn("123-45-6789") is True
    assert validate_ssn("123456789") is True
    assert validate_ssn("123 45 6789") is True

    # Reserved area numbers
    assert validate_ssn("000-45-6789") is False  # 000 area
    assert validate_ssn("666-45-6789") is False  # 666 area
    assert validate_ssn("900-45-6789") is False  # 900+ area
    assert validate_ssn("999-45-6789") is False  # 999 area

    # Group number 00
    assert validate_ssn("123-00-6789") is False

    # Serial number 0000
    assert validate_ssn("123-45-0000") is False

    # Structural violations
    assert validate_ssn("12-345-6789") is False
    assert validate_ssn("123-45-678") is False
    assert validate_ssn("123-45-67890") is False
    assert validate_ssn("") is False
    assert validate_ssn(None) is False


def test_email_and_phone_and_ip_validators():
    """Verify strict RFC email, telephone numbers, and IPv4/IPv6 address validations."""
    # Email
    assert validate_email("john.doe@enterprise.com") is True
    assert validate_email("user+test@sub.domain.co.uk") is True
    assert validate_email("plainaddress") is False
    assert validate_email("@missinguser.com") is False
    assert validate_email("user@.com") is False
    assert validate_email("user@domain..com") is False
    assert validate_email("user@domain.c") is False  # TLD must be >= 2 chars
    assert validate_email("") is False
    assert validate_email(None) is False

    # IP Address
    assert validate_ip_address("192.168.1.1") is True
    assert validate_ip_address("10.0.0.254") is True
    assert validate_ip_address("2001:0db8:85a3:0000:0000:8a2e:0370:7334") is True
    assert validate_ip_address("256.100.0.1") is False  # Octet > 255
    assert validate_ip_address("192.168.1") is False  # Only 3 octets
    assert validate_ip_address("192.168.1.1.1") is False  # 5 octets
    assert validate_ip_address("192.168.01.1") is False  # Leading zero
    assert validate_ip_address("") is False
    assert validate_ip_address(None) is False

    # Phone
    assert validate_phone("+1-800-555-0199") is True
    assert validate_phone("(212) 555-1234") is True
    assert validate_phone("+91-9876543210") is True
    assert validate_phone("9876543210") is True
    assert validate_phone("0000000000") is False  # Uniform digits
    assert validate_phone("1111111111") is False
    assert validate_phone("12345") is False  # Too short
    assert validate_phone("") is False
    assert validate_phone(None) is False


# ==============================================================================
# 2. Text Tokenization and Detokenization Tests
# ==============================================================================

def test_mixed_text_sanitization():
    """Verify scanning and reversible tokenization for text containing multiple PII types."""
    original_text = (
        "Client Jane Doe (Email: jane.doe@acme.org, PAN: ABCDE1234F, "
        "Card: 4532-0151-1283-0366, Phone: +91-9876543210) reported an issue."
    )

    tokenized, entries = pii_vault.tokenize_text(original_text)

    # Assert raw PII is absent from tokenized string
    assert "jane.doe@acme.org" not in tokenized
    assert "ABCDE1234F" not in tokenized
    assert "4532-0151-1283-0366" not in tokenized
    assert "+91-9876543210" not in tokenized

    # Assert typed tokens are present
    assert "PII_EMAIL_0001" in tokenized
    assert "PII_PAN_0001" in tokenized
    assert "PII_CREDIT_CARD_0001" in tokenized
    assert "PII_PHONE_0001" in tokenized

    # Assert audit entries were recorded
    assert len(entries) == 4
    entity_types = {e.entity_type for e in entries}
    assert entity_types == {PIIType.EMAIL, PIIType.PAN, PIIType.CREDIT_CARD, PIIType.PHONE}

    # Reversible detokenization must recreate the exact original text
    recovered_text = pii_vault.detokenize_text(tokenized, authorized=True)
    assert recovered_text == original_text


def test_token_deduplication():
    """Verify that recurring identical PII values in a document reuse the same token."""
    text = (
        "Primary email: support@service.com. "
        "Confirm email by sending to support@service.com or alternate billing@service.com."
    )

    tokenized, entries = pii_vault.tokenize_text(text)

    # support@service.com appears twice, should have token PII_EMAIL_0001 in both places
    assert tokenized.count("PII_EMAIL_0001") == 2
    assert "PII_EMAIL_0002" in tokenized  # billing@service.com gets second token
    assert "support@service.com" not in tokenized

    # Detokenization roundtrip
    detok = pii_vault.detokenize_text(tokenized, authorized=True)
    assert detok == text


# ==============================================================================
# 3. DataFrame Sanitization Tests
# ==============================================================================

def test_dataframe_pii_column_detection_and_tokenization():
    """Verify DataFrame column profiling, selective sanitization, and value preservation."""
    df = pd.DataFrame({
        "customer_name": ["John Doe", "Jane Smith", "Bob Taylor"],
        "email": ["john@example.com", "jane@example.com", "bob@example.com"],
        "pan_number": ["ABCDE1234F", "WXYZP5678Q", "LMNOP9012R"],
        "balance": [12500.50, 43000.00, 8900.25],
        "active": [True, False, True],
    })

    scanner = PIIScanner()
    reports = scanner.scan_dataframe(df)

    assert reports["email"].is_pii_column is True
    assert PIIType.EMAIL in reports["email"].detected_types
    assert reports["pan_number"].is_pii_column is True
    assert PIIType.PAN in reports["pan_number"].detected_types
    assert reports["customer_name"].is_pii_column is False
    assert reports["balance"].is_pii_column is False
    assert reports["active"].is_pii_column is False

    # Tokenize dataframe
    sanitized_df, audit_entries = pii_vault.tokenize_dataframe(df)

    # Check that email and pan columns are replaced with tokens
    assert sanitized_df["email"].iloc[0].startswith("PII_EMAIL_")
    assert sanitized_df["pan_number"].iloc[0].startswith("PII_PAN_")
    assert "john@example.com" not in sanitized_df["email"].values

    # Check non-PII columns are intact
    assert list(sanitized_df["balance"]) == [12500.50, 43000.00, 8900.25]
    assert list(sanitized_df["active"]) == [True, False, True]

    # Authorized detokenization restores original DataFrame values
    restored_df = pii_vault.detokenize_dataframe(sanitized_df, authorized=True)
    pd.testing.assert_frame_equal(restored_df, df)


# ==============================================================================
# 4. Security and Cryptographic Audit Ledger Tests
# ==============================================================================

def test_audit_ledger_no_plaintext_leak():
    """Verify that audit entries never contain raw secret values in any field."""
    raw_card = "4532-0151-1283-0366"
    raw_pan = "ABCDE1234F"
    raw_email = "confidential@secretcorp.com"

    text = f"Records: card={raw_card}, pan={raw_pan}, email={raw_email}"
    _, entries = pii_vault.tokenize_text(text, dataset_id="ds_audit_test_01")

    assert len(entries) == 3
    for entry in entries:
        # Check model structure
        assert isinstance(entry, PIIAuditEntry)
        assert entry.dataset_id == "ds_audit_test_01"
        assert len(entry.salted_sha256) == 64  # SHA-256 hex digest

        # Strict assertion: raw secret values must NOT exist in the entry
        entry_dict = entry.model_dump()
        for field_name, field_val in entry_dict.items():
            val_str = str(field_val)
            assert raw_card not in val_str
            assert raw_pan not in val_str
            assert raw_email not in val_str

        # Preview must be masked
        assert "****" in entry.masked_preview or "***" in entry.masked_preview


def test_unauthorized_detokenization_blocked():
    """Verify that unauthorized detokenization requests raise PermissionError."""
    tokenized, _ = pii_vault.tokenize_text("Admin email: admin@secure.net")

    with pytest.raises(PermissionError, match="Unauthorized access"):
        pii_vault.detokenize_text(tokenized, authorized=False)

    df = pd.DataFrame({"col": [tokenized]})
    with pytest.raises(PermissionError, match="Unauthorized access"):
        pii_vault.detokenize_dataframe(df, authorized=False)


def test_vault_salt_isolation():
    """Verify that session salt prevents cross-vault hash correlation."""
    vault_a = PIITokenVault()
    vault_b = PIITokenVault()

    secret = "secret.user@domain.com"
    _, entry_a = vault_a.get_or_create_token(secret, PIIType.EMAIL)
    _, entry_b = vault_b.get_or_create_token(secret, PIIType.EMAIL)

    # Different vaults have unique random salts; their hashes must not collide
    assert entry_a.salted_sha256 != entry_b.salted_sha256


# ==============================================================================
# 5. Adversarial Real-World Scenarios and Edge Cases
# ==============================================================================

def test_adversarial_order_numbers_not_flagged_as_cards():
    """Verify that random 16-digit order IDs failing Luhn are NOT falsely tokenized."""
    # 16-digit number constructed to fail Luhn checksum: 9876543210987654
    order_id_1 = "9876543210987654"
    assert validate_luhn(order_id_1) is False

    text = f"Order #{order_id_1} was shipped to customer."
    tokenized, entries = pii_vault.tokenize_text(text)

    # Order ID must not be tokenized as credit card
    assert order_id_1 in tokenized
    assert "PII_CREDIT_CARD_" not in tokenized
    assert len(entries) == 0


def test_adversarial_whitespace_and_punctuation():
    """Verify detection when PII is embedded inside complex punctuation, quotes, and newlines."""
    text = (
        "Notes:\n"
        "- [EMAIL]: 'alice.smith@hospital.org'!\n"
        "- (CARD): \"4532-0151-1283-0366\"...\n"
        "- {PAN}: <ABCDE1234F>?\n"
    )

    tokenized, entries = pii_vault.tokenize_text(text)

    assert "alice.smith@hospital.org" not in tokenized
    assert "4532-0151-1283-0366" not in tokenized
    assert "ABCDE1234F" not in tokenized

    assert "PII_EMAIL_" in tokenized
    assert "PII_CREDIT_CARD_" in tokenized
    assert "PII_PAN_" in tokenized

    # Roundtrip restores exact quotes and bracket characters
    restored = pii_vault.detokenize_text(tokenized, authorized=True)
    assert restored == text


def test_adversarial_empty_and_null_inputs():
    """Verify robust handling of empty strings, None, and non-string types."""
    assert pii_vault.tokenize_text("") == ("", [])
    assert pii_vault.tokenize_text(None) == (None, [])
    assert pii_vault.detokenize_text("") == ""
    assert pii_vault.detokenize_text(None) is None

    # Empty DataFrame
    empty_df = pd.DataFrame()
    sanitized, entries = pii_vault.tokenize_dataframe(empty_df)
    assert sanitized.empty
    assert entries == []

    # DataFrame with None and NaNs
    df_with_nans = pd.DataFrame({
        "email": ["user@test.com", None, float("nan")],
        "count": [1, 2, 3],
    })
    sanitized_df, entries = pii_vault.tokenize_dataframe(df_with_nans)
    assert sanitized_df["email"].iloc[0].startswith("PII_EMAIL_")
    assert pd.isna(sanitized_df["email"].iloc[1])
    assert pd.isna(sanitized_df["email"].iloc[2])


def test_adversarial_sql_and_script_injection_payloads():
    """Verify that hostile SQL injection or XSS payloads do not break tokenization."""
    hostile_input = (
        "Robert'); DROP TABLE Users;-- "
        "<script>alert('xss')</script> "
        "Contact: hacker@injection.net with PAN: ABCDE1234F"
    )

    tokenized, entries = pii_vault.tokenize_text(hostile_input)

    assert "hacker@injection.net" not in tokenized
    assert "ABCDE1234F" not in tokenized
    assert "DROP TABLE" in tokenized  # Injections untouched
    assert "<script>" in tokenized

    # Complete lossless roundtrip
    restored = pii_vault.detokenize_text(tokenized, authorized=True)
    assert restored == hostile_input


def test_adversarial_high_concurrency():
    """Verify thread safety under high concurrent tokenization requests."""
    def worker(idx: int):
        val = f"worker_{idx}@company.com"
        text = f"Worker {idx} data: {val} with card 4532015112830366"
        tokenized, entries = pii_vault.tokenize_text(text)
        assert val not in tokenized
        restored = pii_vault.detokenize_text(tokenized, authorized=True)
        assert restored == text
        return len(entries)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, i) for i in range(50)]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert len(results) == 50
    # Ledger should contain recorded entries
    ledger = pii_vault.get_audit_ledger()
    assert len(ledger) >= 50
