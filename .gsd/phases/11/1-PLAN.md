---
phase: 11
plan: 1
wave: 1
depends_on: []
gap_closure: false
---

# Plan 11.1: Offline Hardware Fingerprinting & HMAC Node License Engine

## Objective
Implement DataPilot OS's enterprise air-gapped node licensing engine (`backend/licensing/node_license.py`). This engine generates deterministic, cross-platform hardware fingerprints (combining CPU ID, Motherboard UUID, and MAC address) with 100% offline local inspection (zero network calls, zero telemetry). It issues and validates cryptographically signed HMAC-SHA256 license tokens enforcing tier limits (Community vs Enterprise Node), node binding, maximum worker concurrency, validity windows, and feature flags. It provides tamper-proof license file parsing and validation with strict error handling, alongside an adversarial unit test suite (`tests/test_node_license.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 4: Air-Gapped Node Licensing & Private Server Daemon)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 11: Air-Gapped Node Licensing & Private Server Daemon)
- [backend/main.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/main.py) (Backend API server architecture)

## Tasks

<task type="auto">
  <name>Implement Deterministic Hardware Fingerprinting and HMAC Cryptographic Node License Engine</name>
  <files>
    backend/licensing/__init__.py
    backend/licensing/node_license.py
  </files>
  <action>
    Build the offline node licensing engine in `backend/licensing/node_license.py` using Python's `hashlib`, `hmac`, `uuid`, and `platform` standard modules alongside Pydantic data models.

    Steps:
    1. Implement `HardwareFingerprintGenerator`:
       - `get_hardware_fingerprint() -> str`:
         * Cross-platform hardware component harvesting:
           - CPU ID / processor info: On Windows inspect via `wmic cpu get processorid` (or `powershell (Get-CimInstance Win32_Processor).ProcessorId`), on Linux read `/proc/cpuinfo`, on macOS run `sysctl -n machdep.cpu.brand_string`, with fallback to `platform.processor()` + `platform.machine()`.
           - Motherboard / System UUID: On Windows run `wmic csproduct get uuid` (or `powershell (Get-CimInstance Win32_ComputerSystemProduct).UUID`), on Linux read `/sys/class/dmi/id/product_uuid`, on macOS query `ioreg -rd1 -c IOPlatformExpertDevice`, with fallback to `uuid.getnode()`.
           - Primary MAC address: extract via `uuid.getnode()` formatted as uppercase colon-separated hex MAC.
         * Normalize whitespace, strip trailing carriage returns, concatenate components: `f"CPU:{cpu}|MB:{mb}|MAC:{mac}"`.
         * Compute SHA-256 hex digest. Return a canonical 64-character hex string prefixed with `DPNODE-` (e.g. `DPNODE-4f8a...`).
         * Strict offline isolation: strictly local OS calls, zero external sockets, zero HTTP/DNS telemetry.
    2. Define Pydantic Models:
       - `LicenseTier`: Enum (`COMMUNITY`, `ENTERPRISE_NODE`, `ENTERPRISE_CLUSTER`).
       - `LicensePayload`:
         * `license_id`: str (UUIDv4)
         * `customer_id`: str (e.g. `CORP-ACME-8821`)
         * `customer_name`: str
         * `node_fingerprint`: str (canonical hardware hash or `*` for unrestricted evaluation/cluster licenses)
         * `tier`: LicenseTier
         * `max_workers`: int (1 for Community, default 8-16 for Enterprise Node)
         * `issued_at`: int (UNIX epoch timestamp)
         * `expires_at`: int (UNIX epoch timestamp)
         * `features`: List[str] (e.g. `["intranet_daemon", "multi_client", "duckdb_streaming", "unlimited_pii_vault"]`)
       - `LicenseValidationResult`:
         * `valid`: bool
         * `status`: str (`"VALID"`, `"EXPIRED"`, `"TAMPERED_SIGNATURE"`, `"HARDWARE_MISMATCH"`, `"MALFORMED_TOKEN"`, `"COMMUNITY_DEFAULT"`)
         * `payload`: Optional[LicensePayload]
         * `message`: str
    3. Implement `NodeLicenseEngine`:
       - Default master signing key resolved from `DATAPILOT_LICENSE_MASTER_KEY` environment variable (falling back to a development master signing key for offline environments).
       - `generate_license(customer_id: str, customer_name: str, node_fingerprint: str, tier: LicenseTier, max_workers: int, expires_at: int, features: Optional[List[str]] = None, issued_at: Optional[int] = None, secret_key: Optional[str] = None) -> str`:
         * Builds `LicensePayload`.
         * Converts to canonical JSON (`json.dumps(payload.model_dump(), sort_keys=True, separators=(',', ':'))`).
         * Encodes payload bytes to URL-safe Base64 without trailing padding.
         * Computes HMAC-SHA256 signature of the base64 payload string using the secret key.
         * Returns token formatted as `<base64_payload>.<signature_hex>`.
       - `validate_license(token: str, current_fingerprint: Optional[str] = None, secret_key: Optional[str] = None) -> LicenseValidationResult`:
         * Validates token format: exactly two parts split by `.`.
         * Decodes base64 payload and parses JSON into `LicensePayload`.
         * Computes expected HMAC-SHA256 and validates signature using constant-time `hmac.compare_digest(signature, expected_sig)`. If mismatch, returns `valid=False, status="TAMPERED_SIGNATURE"`.
         * Expiration check: if `time.time() > payload.expires_at`, returns `valid=False, status="EXPIRED"`.
         * Clock tampering check: if `time.time() < payload.issued_at - 300` (allowing 5m clock drift), returns `valid=False, status="INVALID_TIMESTAMP"`.
         * Hardware check: if `payload.node_fingerprint != "*"` and `current_fingerprint` is provided and `payload.node_fingerprint != current_fingerprint`, returns `valid=False, status="HARDWARE_MISMATCH"`.
         * If all pass, returns `valid=True, status="VALID", payload=payload`.
       - `get_community_license() -> LicenseValidationResult`:
         * Returns valid default community license: tier `COMMUNITY`, `max_workers=1`, localhost only, never expiring, default desktop features.
       - File management:
         * `load_license_file(path: Optional[str | Path] = None) -> LicenseValidationResult`: resolves path from argument, `DATAPILOT_LICENSE_FILE` env var, or default `.datapilot/node.license`. If file missing, returns `get_community_license()`. If file corrupted, returns `valid=False, status="MALFORMED_TOKEN"`.
         * `save_license_file(token: str, path: Optional[str | Path] = None) -> Path`: creates parent directory and writes token to disk.

    AVOID: Hardcoded mock license bypasses or trusting client claims without cryptographic verification.
    USE: `hmac.compare_digest` for timing attack immunity and deterministic JSON serialization (`sort_keys=True`).
  </action>
  <verify>
    python -c "from backend.licensing.node_license import NodeLicenseEngine, get_hardware_fingerprint, LicenseTier; fp = get_hardware_fingerprint(); print('Fingerprint:', fp); engine = NodeLicenseEngine(); token = engine.generate_license('C1', 'Acme Corp', fp, LicenseTier.ENTERPRISE_NODE, 8, 2000000000, ['intranet_daemon']); res = engine.validate_license(token, fp); assert res.valid and res.status == 'VALID', res.message; print('Engine verified successfully')"
  </verify>
  <done>
    `backend/licensing/node_license.py` exists, exports `HardwareFingerprintGenerator`, `get_hardware_fingerprint`, `NodeLicenseEngine`, `LicenseTier`, and `LicensePayload`. Generates stable fingerprints and validates HMAC signatures with 100% offline isolation.
  </done>
</task>

<task type="auto">
  <name>Implement Unit and Adversarial Test Suite for Node License Engine</name>
  <files>
    tests/test_node_license.py
  </files>
  <action>
    Construct a comprehensive unit and adversarial test suite in `tests/test_node_license.py` adhering to Pillar 5 (Zero-Compromise Implementation & Adversarial Testing).

    Steps:
    1. Deterministic Hardware Fingerprint Tests:
       - Verify repeated calls to `get_hardware_fingerprint()` return the identical hash string.
       - Verify fingerprint starts with `DPNODE-` and has a 64-character SHA-256 hex body.
       - Verify fingerprint handles mocked OS platform variations (Windows wmic/powershell, Linux /proc/cpuinfo, macOS sysctl) gracefully.
    2. Happy Path License Generation & Verification:
       - Generate valid Enterprise Node license with customer ID, max workers (8), expiry in the future, and features.
       - Verify `validate_license` with matching fingerprint returns `valid=True, status="VALID"`.
       - Test wildcard node fingerprint (`"*"`) validates successfully across any simulated hardware fingerprint.
    3. Adversarial Tamper & Hostile Tests:
       - Signature corruption: alter one character of the HMAC signature -> `valid=False, status="TAMPERED_SIGNATURE"`.
       - Payload tampering: decode base64 payload, alter `max_workers` from 2 to 32 or elevate `tier` to `ENTERPRISE_CLUSTER`, re-encode base64 without changing signature -> `valid=False, status="TAMPERED_SIGNATURE"`.
       - Hardware spoofing: issue license for `DPNODE-1111`, attempt validation on simulated machine `DPNODE-2222` -> `valid=False, status="HARDWARE_MISMATCH"`.
       - Expired license: issue license with `expires_at = time.time() - 3600` -> `valid=False, status="EXPIRED"`.
       - Future clock tampering: issue license with `issued_at = time.time() + 86400` -> `valid=False`.
       - Malformed token testing:
         * Empty token `""` -> `status="MALFORMED_TOKEN"`.
         * Token with no delimiter `"abc"` -> `status="MALFORMED_TOKEN"`.
         * Token with corrupted base64 -> `status="MALFORMED_TOKEN"`.
         * Token with corrupted JSON payload -> `status="MALFORMED_TOKEN"`.
         * Token containing null bytes or SQL/script injection strings -> fails gracefully without crashing.
       - Wrong signing key: validate token with a mismatched HMAC secret key -> `valid=False, status="TAMPERED_SIGNATURE"`.
    4. Community Default & File Persistence Tests:
       - Calling `load_license_file` when the file does not exist returns Community license (`COMMUNITY`, 1 worker, localhost only).
       - Test writing a valid token to temporary file using `save_license_file` and reading it back via `load_license_file`.
       - Test writing garbage text to the license file -> `load_license_file` detects malformed token and refuses to authenticate as Enterprise.

    AVOID: Tautological tests that replicate implementation shortcuts.
    USE: Real cryptographic checks, tamper permutations, and boundary condition assertions.
  </action>
  <verify>
    python -m pytest tests/test_node_license.py -v
  </verify>
  <done>
    `tests/test_node_license.py` executes with all test cases passing, covering positive generation, hardware stability, signature tampering, hardware mismatch, expiry, malformed tokens, and community fallback.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] Hardware fingerprinting executes 100% offline with zero telemetry or network calls.
- [ ] License tokens are signed with HMAC-SHA256 and checked using constant-time comparison.
- [ ] Tampered tokens, expired tokens, and hardware mismatches are detected and rejected.
- [ ] Community fallback allows desktop single-worker operation when no license file is installed.
- [ ] All unit and adversarial tests pass with exit code 0.

## Success Criteria
- [ ] All tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in tests
