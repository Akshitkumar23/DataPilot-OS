---
phase: 15
plan: 2
wave: 1
depends_on: []
files_modified:
  - tests/test_security_boundaries.py
  - backend/licensing/node_license.py
  - backend/server_daemon.py
  - backend/api/datasets.py
autonomous: true
gap_closure: false

must_haves:
  truths:
    - "Bit-flipped license signatures and modified payload fields are detected as tampered and rejected with SIGNATURE_MISMATCH"
    - "Expired licenses and clock-tampered timestamps fail validation with explicit error reasons (LICENSE_EXPIRED, INVALID_TIMESTAMP)"
    - "Hardware fingerprint spoofing is prevented by enforcing strict node binding against local machine hardware hashes"
    - "Directory traversal attacks (../../etc/passwd, %2e%2e, null bytes) are blocked with structured error responses"
    - "Node licensing, execution receipts, and dataset profiling operate in 100% air-gapped isolation with zero outbound network calls"
  artifacts:
    - "tests/test_security_boundaries.py exists and validates license tampering, hardware spoofing, path containment, and air-gapped isolation"
    - "Production licensing, server daemon, and API routes pass 100% of security boundary tests"
---

# Plan 15.2: Air-Gapped License Tampering & Security Boundaries

## Objective
Author and execute an adversarial security test suite (`tests/test_security_boundaries.py`) validating DataPilot OS's air-gapped security boundaries. The suite systematically attacks the offline licensing engine with bit-flipped cryptographic signatures, payload tampering (privilege escalation), expired dates, clock-tampering, and hardware fingerprint spoofing. It also tests directory traversal containment (`../../etc/passwd`, `%2e%2e`, null bytes) across dataset ingestion endpoints, and empirically proves 100% air-gapped isolation (zero outbound network or telemetry requests). Under Red-Green-Refactor, all production security guards are hardened to fail closed.

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 4: Air-Gapped Node Licensing & Private Server Daemon)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 15: Adversarial Real-World Verification)
- [backend/licensing/node_license.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/licensing/node_license.py) (Hardware fingerprinting & HMAC license engine)
- [backend/server_daemon.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/server_daemon.py) (Headless private server daemon)
- [backend/api/datasets.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/api/datasets.py) (Dataset path resolution & file ingestion)

## Tasks

<task type="auto">
  <name>Author Air-Gapped License Tampering, Expiration, and Hardware Fingerprint Spoofing Tests</name>
  <files>
    tests/test_security_boundaries.py
  </files>
  <action>
    Create `tests/test_security_boundaries.py` with decoupled black-box pytest cases testing hostile tampering against the offline node licensing engine and server daemon.

    Steps:
    1. Cryptographic Signature Tampering Tests:
       - `test_adversarial_license_signature_bit_flip`: Generates a valid `ENTERPRISE_NODE` license token with HMAC-SHA256 signature. Modifies a single hex character in the signature string. Asserts `NodeLicenseEngine.verify_license()` returns `valid=False, tampered=True, reason="SIGNATURE_MISMATCH"`.
       - `test_adversarial_license_payload_tampering`: Modifies payload fields without updating signature (e.g. escalating `tier` from `"COMMUNITY"` to `"ENTERPRISE_NODE"`, increasing `max_workers` from 1 to 64, or altering `customer_id`). Asserts verification immediately fails with `tampered=True`.
       - `test_adversarial_malformed_license_format`: Feeds truncated base64, random byte strings, and non-JSON tokens to `load_license_file()`. Asserts structured `LicenseFormatError` without unhandled crashes.
    2. Expiration and Clock Tampering Tests:
       - `test_adversarial_license_expired`: Generates license with `expires_at` in the past (e.g. 1 hour ago, 30 days ago). Asserts verification returns `valid=False, reason="LICENSE_EXPIRED"`.
       - `test_adversarial_license_clock_tampering_future_issued`: Generates license with `issued_at` set 30 days in the future relative to the system clock. Asserts rejection with `valid=False, reason="INVALID_TIMESTAMP"`.
       - `test_adversarial_license_negative_duration`: Generates license where `expires_at < issued_at`. Asserts rejection during validation.
    3. Hardware Fingerprint Spoofing and Node Binding:
       - `test_adversarial_license_hardware_mismatch`: Generates a license bound to `DPNODE-AAAAAAAAAAAAAAAA...`. Validates against a simulated machine reporting `DPNODE-BBBBBBBBBBBBBBBB...`. Asserts validation returns `valid=False, reason="NODE_FINGERPRINT_MISMATCH"`.
       - `test_adversarial_license_wildcard_evaluation`: Verifies that a license with `node_fingerprint="*"` successfully validates across multiple different hardware fingerprints when signature and dates are valid.
       - `test_adversarial_server_daemon_intranet_gate`: Tests `ServerDaemon.validate_startup_constraints()` attempting to bind to `0.0.0.0` or `--intranet-mode` with a Community license, expired license, or tampered license. Asserts `LicenseEnforcementError` is raised and server refuses to bind.

    AVOID: Relying on hardcoded timestamps; compute relative epochs (`time.time() - 3600`) dynamically.
    USE: Deterministic HMAC key injection and mock hardware environments to test cross-node isolation cleanly.
  </action>
  <verify>
    pytest tests/test_security_boundaries.py -k "license or hardware or daemon" -v
  </verify>
  <done>
    All license tampering, expiration, and hardware spoofing adversarial tests in `tests/test_security_boundaries.py` are executed and verified.
  </done>
</task>

<task type="auto">
  <name>Author Directory Traversal Containment and Offline Air-Gapped Network Isolation Tests</name>
  <files>
    tests/test_security_boundaries.py
  </files>
  <action>
    Expand `tests/test_security_boundaries.py` with security tests validating directory traversal containment and verifying 100% air-gapped isolation with zero network telemetry.

    Steps:
    1. Directory Traversal & Path Injection Containment:
       - `test_adversarial_traversal_relative_parent_escape`: Submits relative paths escaping working directories (e.g. `../../../../etc/passwd`, `..\\..\\Windows\\System32\\drivers\\etc\\hosts`) to `/api/datasets/connect` and `/api/datasets/excel-sheets`. Asserts requests fail cleanly with 400/404 and do NOT read or return sensitive system file contents.
       - `test_adversarial_traversal_url_encoded`: Submits URL-encoded traversal payloads (`%2e%2e%2f`, `%252e%252e%252f`) to dataset routes. Asserts path resolution blocks directory escaping.
       - `test_adversarial_traversal_null_byte_injection`: Submits null-byte poisoned paths (e.g. `sample.csv\x00.exe`, `valid.parquet\x00/../../etc/shadow`). Asserts clean validation rejection without filesystem errors.
       - `test_adversarial_traversal_folder_reconciler`: Submits hostile folder paths with traversal to the folder reconciler endpoint (`/api/workflows/reconcile-folder`). Asserts folder validation restricts scanning to legitimate directories.
    2. 100% Offline Air-Gapped Network Isolation Audit:
       - `test_adversarial_air_gap_zero_network_calls`:
         * Monkeypatches `socket.socket.connect`, `socket.create_connection`, and standard HTTP libraries to raise `RuntimeError("Air-gapped security violation: external network connection attempted")`.
         * Executes full license verification, hardware fingerprint generation, dataset connection, dataset profiling, EDA calculation, receipt generation, and receipt signature verification while network blocking is active.
         * Asserts all operations succeed with zero network errors, empirically proving zero outbound telemetry or license phone-home calls.

    AVOID: Making real network connections or touching real system configuration files outside `tmp_path`.
    USE: Pytest `monkeypatch` fixture to intercept socket connections and prove offline isolation.
  </action>
  <verify>
    pytest tests/test_security_boundaries.py -k "traversal or air_gap" -v
  </verify>
  <done>
    Directory traversal containment and air-gapped offline isolation tests are fully implemented and verified.
  </done>
</task>

<task type="auto">
  <name>Red-Green-Refactor Security Boundaries, Licensing Guards, and Path Sanitization</name>
  <files>
    backend/licensing/node_license.py
    backend/server_daemon.py
    backend/api/datasets.py
    tests/test_security_boundaries.py
  </files>
  <action>
    Execute the complete `tests/test_security_boundaries.py` suite. Identify all security edge cases, traversal risks, or licensing vulnerabilities. Refactor production security modules to enforce strict fail-closed policies.

    Steps:
    1. Run `pytest tests/test_security_boundaries.py -v` to detect any failing security invariants.
    2. Refactor `backend/licensing/node_license.py`:
       - Enforce constant-time HMAC verification using `hmac.compare_digest` to eliminate timing side-channels.
       - Validate payload integrity before checking dates or node bindings; if payload hash does not match signature, immediately flag `tampered=True`.
       - Enforce explicit error reason codes: `SIGNATURE_MISMATCH`, `LICENSE_EXPIRED`, `INVALID_TIMESTAMP`, `NODE_FINGERPRINT_MISMATCH`.
    3. Refactor `backend/server_daemon.py`:
       - Harden `validate_startup_constraints()`: fail closed before any socket binding if license validation is unsuccessful.
       - Disallow multi-worker concurrency and intranet binding for Community tier licenses.
    4. Refactor `backend/api/datasets.py`:
       - Harden path validation in `connect_local_dataset` and `get_excel_sheets`.
       - Canonicalize paths using `os.path.abspath(os.path.normpath(...))`.
       - Reject paths containing null bytes (`\x00`).
       - Ensure non-existent or inaccessible files raise clean 404/400 exceptions with structured error details instead of raw OS tracebacks.
    5. Re-run `pytest tests/test_security_boundaries.py -v` to confirm 100% green passing status.

    AVOID: Weakening security checks or introducing permissive fallback modes.
    USE: Fail-closed architecture where unauthorized or ambiguous security conditions always reject execution.
  </action>
  <verify>
    pytest tests/test_security_boundaries.py -v
  </verify>
  <done>
    `pytest tests/test_security_boundaries.py -v` passes 100% of test cases with zero failures, zero errors, and zero skips.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `tests/test_security_boundaries.py` exists with complete coverage of license tampering, hardware spoofing, directory traversal, and air-gapped isolation.
- [ ] Cryptographic signature tampering and payload modifications are detected as tampered and rejected with `SIGNATURE_MISMATCH`.
- [ ] Expired and pre-dated licenses fail validation with structured reason codes.
- [ ] Hardware fingerprint spoofing is prevented; unauthorized node binding is rejected.
- [ ] Directory traversal attempts (`../../`, `%2e%2e`, null bytes) fail cleanly without accessing unauthorized system files.
- [ ] All operations complete offline with zero network calls under air-gapped socket blocking.
- [ ] All tests in `tests/test_security_boundaries.py` pass cleanly.

## Success Criteria
- [ ] All 3 tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in existing test suite
