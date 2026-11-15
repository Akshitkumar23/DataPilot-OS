---
phase: 14
plan: 1
wave: 1
depends_on: []
files_modified:
  - src/components/WorkflowsStudio.jsx
  - src/components/ReceiptsModal.jsx
  - src/components/GovernancePanel.jsx
  - src/components/Ribbon.jsx
  - src/App.jsx
  - tests/ui_components.test.js
autonomous: true
gap_closure: false

must_haves:
  truths:
    - "WorkflowsStudio provides a high-contrast dark workstation interface with Folder Reconciler directory scanning, schema divergence alignment viewer, and batch reconciliation progress HUD"
    - "ReceiptsModal renders cryptographic execution receipts with SHA-256 digests, HMAC-SHA256 signature verification shields, Bessel/LeakGuard/Tukey badges, and JSON/HTML export buttons"
    - "GovernancePanel renders active PII protection controls, column-level PII detection ratios (Luhn, Verhoeff, PAN, SSN), tokenization toggles, and immutable audit log records"
    - "Ribbon navigation exposes Workflows and Governance tabs, and App.jsx renders all new studios conditionally based on activeModule"
    - "UI component contracts and production Vite build pass without errors"
  artifacts:
    - "src/components/WorkflowsStudio.jsx exists and exports WorkflowsStudio component"
    - "src/components/ReceiptsModal.jsx exists and exports ReceiptsModal component"
    - "src/components/GovernancePanel.jsx exists and exports GovernancePanel component"
    - "tests/ui_components.test.js exists and passes with node"
---

# Plan 14.1: UI Workflows Studio & Execution Receipts Modal

## Objective
Implement the dark workstation UI components for DataPilot OS Pillar 7 ("Zero Ghichpich"): the 10x Hero Workflow Studio (`src/components/WorkflowsStudio.jsx`), the immutable cryptographic audit receipt viewer (`src/components/ReceiptsModal.jsx`), and the enterprise PII governance panel (`src/components/GovernancePanel.jsx`). Integrate them cleanly into the Ribbon tab navigation and main App workspace shell, styled with high-contrast workstation tokens (`#090d16` canvas, `#0f172a` cards, `#1e293b` borders, Lucide icons). Verify implementation with an automated component contract test suite (`tests/ui_components.test.js`) and Vite production build.

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 1: Execution Receipts, Pillar 2: Governance & PII, Pillar 6: Folder Reconciler, Pillar 7: High-End Workstation UI)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 14: Clean Dark Workstation UI Polish & Workflow Hub)
- [src/components/Ribbon.jsx](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/components/Ribbon.jsx) (Workstation navigation tabs & quick actions)
- [src/App.jsx](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/App.jsx) (Main application shell & module view router)
- [src/index.css](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/index.css) (Dark workstation design tokens & utility styles)

## Tasks

<task type="auto">
  <name>Build WorkflowsStudio.jsx (Folder Batch Reconciler) and GovernancePanel.jsx (PII Shield & Audit Ledger)</name>
  <files>
    src/components/WorkflowsStudio.jsx
    src/components/GovernancePanel.jsx
  </files>
  <action>
    Construct `src/components/WorkflowsStudio.jsx` and `src/components/GovernancePanel.jsx` using React 19, Lucide React icons, and DataPilot dark workstation tokens (`#090d16`, `#0f172a`, `#1e293b`, `#f8fafc`, `#38bdf8`, `#10b981`).

    Steps:
    1. Build `src/components/WorkflowsStudio.jsx`:
       - High-level layout: Two-column or tabbed studio view: (A) "10x Folder Auto-Reconciler" and (B) "Batch Workflows & Historical Jobs".
       - Folder Auto-Reconciler controls:
         * Directory path input field with "Browse Folder" button and a drag-and-drop dropzone supporting directory drops.
         * Configuration controls: file pattern checkboxes (`.csv`, `.xlsx`, `.parquet`), recursive scan toggle, optional primary key / join column override input.
         * "Scan Directory" button calling reconciliation scan API or simulation fallback if backend endpoint is offline.
       - Schema Divergence Viewer:
         * Ingested files table showing filename, file size, row count, column count, and detected schema status.
         * Column Synonym Alignment matrix: visual indicator matching synonymous column names across periods (e.g. `cust_id` <-> `customer_number` <-> `client_id`).
         * Data Type Divergences warning badges (e.g. `order_date` as `datetime64` in file A vs `string` in file B).
         * Missing Period Fields indicator (e.g. `discount_pct` present in Q2-Q4 but missing in Q1).
       - Reconciliation Execution & Progress HUD:
         * "Execute Batch Reconciliation" button.
         * Multi-stage progress indicator: `IDLE` -> `SCANNING` -> `PARSING_SCHEMAS` -> `ALIGNING_COLUMNS` -> `DETECTING_DRIFT` -> `SYNTHESIZING_REPORT` -> `COMPLETED`.
         * Stage duration timer and progress bar with stage labels.
       - Consolidated Output Card:
         * Summary metrics: Total Records Aligned, Schema Divergences Resolved, Drift Anomalies Detected.
         * Action buttons: "Export Consolidated Dataset (CSV / Parquet)" and "View Cryptographic Execution Receipt".
       - Historical Jobs Hub:
         * List of past workflow executions fetched from `/api/workflows` with status tags (`SUCCEEDED`, `FAILED`, `RUNNING`), timestamp, and receipt viewer link.

    2. Build `src/components/GovernancePanel.jsx`:
       - Header Banner:
         * ShieldCheck icon with "Enterprise Data Governance & PII Protection Vault".
         * Global PII Masking toggle: "Reversible Pseudonymization Vault" (Active / Bypass) with visual warning when bypassed.
         * "100% Air-Gapped Local Inspection" badge verifying zero cloud leakage.
       - Column PII Inspection Grid:
         * Inspects active dataset schema or loaded dataset columns.
         * Lists detected PII entities per column with validation method badge: Credit Card (`Luhn Checksum`), Indian PAN (`Format Regex`), Indian Aadhaar (`Verhoeff Algorithm`), US SSN (`Area/Group Validator`), Email (`RFC 5322`), Phone (`E.164/NANP/IN`), IP Address (`IPv4/IPv6`).
         * PII Match Percentage bar (`pii_ratio`) and sample tokenized preview (e.g. `PII_PAN_0001`, `****-****-****-1234`).
         * "Reveal Raw Data (Authorized Local Auditor Only)" toggle with security confirmation prompt.
       - Governance Audit Trail Viewer:
         * Fetches immutable audit logs from `/api/governance/audit` (or displays governed session events).
         * Table showing Event ID, Timestamp, Action (`PII_TOKENIZED`, `COLUMN_MASKED`, `SCHEMA_SANITIZED`), Target Column, Operator, and Cryptographic Hash.

    AVOID: Cluttered, visually noisy layouts ("ghichpich"). Maintain 16px-24px padding, clear section headers, muted borders (`#1e293b`), and subtle card backgrounds (`#0f172a`).
    USE: Lucide React icons (`FolderSync`, `Split`, `ShieldCheck`, `ShieldAlert`, `FileSpreadsheet`, `Lock`, `Unlock`, `Download`, `RefreshCw`, `CheckCircle2`, `AlertTriangle`).
  </action>
  <verify>
    node -e "import('./src/components/WorkflowsStudio.jsx').then(() => import('./src/components/GovernancePanel.jsx')).then(() => console.log('WorkflowsStudio and GovernancePanel imports valid'))"
  </verify>
  <done>
    Both WorkflowsStudio.jsx and GovernancePanel.jsx exist, export valid React components, include all required UI controls, and compile cleanly in Node.
  </done>
</task>

<task type="auto">
  <name>Build ReceiptsModal.jsx (Cryptographic Provenance Viewer) and Wire into Ribbon & App Navigation</name>
  <files>
    src/components/ReceiptsModal.jsx
    src/components/Ribbon.jsx
    src/App.jsx
  </files>
  <action>
    Construct `src/components/ReceiptsModal.jsx` and integrate Workflows, Governance, and Receipts into `src/components/Ribbon.jsx` and `src/App.jsx`.

    Steps:
    1. Build `src/components/ReceiptsModal.jsx`:
       - Modal overlay backdrop (`rgba(5, 8, 17, 0.85)` with blur effect) and centered dialog card (`background: #0f172a`, `border: 1px solid #1e293b`, `maxWidth: 840px`).
       - Header:
         * Lock / Shield icon, title "DataPilot Execution Receipt", and Receipt ID badge.
         * HMAC Verification Status Shield: Green `HMAC-SHA256 SIGNATURE VALID` badge if verified, or Red `TAMPERED / INVALID SIGNATURE` badge if verification failed.
         * UTC Timestamp and execution capability badge (`CLEAN`, `TRANSFORM`, `EDA`, `ML`, `SQL`, `WORKFLOW`).
       - Cryptographic Fingerprints Grid (4 cards):
         * (1) Input Dataset Fingerprint: SHA-256 digest, row/col count, dataset name.
         * (2) Code AST Record: normalized AST SHA-256 digest, runtime language (Python/DuckDB/Pipeline).
         * (3) Model & Prompt Record: model ID (e.g. `gemma4:e2b`), provider (`ollama`/`llama_cpp`/`byok`), prompt hash.
         * (4) Output Artifacts: SHA-256 digests of generated dataframes, charts, or HTML reports.
       - Statistical Validation & Leak Guards Checks (3 pills):
         * Bessel Correction Verified: $ddof=1$ sample variance guarantee.
         * Leak Guard Validated: Preprocessor fit strictly on train split without test contamination.
         * Tukey Fences Applied: $[Q_1 - 1.5\text{IQR}, Q_3 + 1.5\text{IQR}]$ bounds checked.
       - Modal Actions Footer:
         * "Copy Receipt JSON" (copies formatted canonical JSON with signature to clipboard).
         * "Download .receipt.json" (triggers `.receipt.json` file download).
         * "Download HTML Badge" (triggers standalone verified HTML audit badge download).
         * "Close" button and `Escape` key listener.

    2. Update `src/components/Ribbon.jsx`:
       - Add `workflows` module tab (`{ id: 'workflows', label: 'Workflows', icon: FolderSync or GitFork }`).
       - Add `governance` module tab (`{ id: 'governance', label: 'Governance', icon: ShieldCheck }`).
       - Add a quick action button in the Ribbon action bar: "Audit Receipt" (Shield icon) that triggers `onOpenReceiptModal`.
       - Ensure `workflows` and `governance` tabs are clickable without requiring an active dataset loaded (they handle multi-file folders and system-wide audit records).

    3. Update `src/App.jsx`:
       - Import `WorkflowsStudio`, `GovernancePanel`, and `ReceiptsModal`.
       - Add state `isReceiptModalOpen` (boolean) and `activeReceipt` (object or null).
       - Add handlers: `handleOpenReceiptModal(receiptData)` and `handleCloseReceiptModal()`.
       - Render view branches in the main workspace body:
         * `{activeModule === 'workflows' && <WorkflowsStudio activeDataset={activeDataset} onOpenReceipt={handleOpenReceiptModal} />}`
         * `{activeModule === 'governance' && <GovernancePanel activeDataset={activeDataset} />}`
       - Render `<ReceiptsModal isOpen={isReceiptModalOpen} receipt={activeReceipt} onClose={handleCloseReceiptModal} />`.

    AVOID: Breaking existing tabs (`home`, `preview`, `connect`, `clean`, `transform`, `stats`, `ml`, `reports`, `code`, `agent`).
    USE: Clean conditional rendering and prop callbacks so any module can trigger the Receipts modal.
  </action>
  <verify>
    node -e "import('./src/components/ReceiptsModal.jsx').then(() => import('./src/components/Ribbon.jsx')).then(() => import('./src/App.jsx')).then(() => console.log('ReceiptsModal, Ribbon, and App imports valid'))"
  </verify>
  <done>
    ReceiptsModal exists with complete cryptographic display, Ribbon exposes Workflows and Governance tabs, and App.jsx renders them based on activeModule.
  </done>
</task>

<task type="auto">
  <name>Create Automated UI Component Verification Suite and Verify Production Build</name>
  <files>
    tests/ui_components.test.js
  </files>
  <action>
    Create `tests/ui_components.test.js` using Node.js standard assertions (`node:assert`) and static AST/content inspection to test component contracts, exports, and design consistency.

    Steps:
    1. Create `tests/ui_components.test.js`:
       - Statically inspect `src/components/WorkflowsStudio.jsx`:
         * Verify default export exists.
         * Verify presence of Folder Reconciler UI elements (directory input, drag-and-drop area, schema divergence table, progress HUD states).
         * Verify dark workstation design tokens (`#090d16`, `#0f172a`, `#1e293b`).
       - Statically inspect `src/components/ReceiptsModal.jsx`:
         * Verify default export exists.
         * Verify cryptographic fields: SHA-256 fingerprint display, HMAC signature verification badge, Bessel check, Leak Guard check, Tukey fences check.
         * Verify export actions: JSON copy/download handlers and HTML badge export.
       - Statically inspect `src/components/GovernancePanel.jsx`:
         * Verify default export exists.
         * Verify PII detection types (Luhn for Credit Cards, Verhoeff for Aadhaar, PAN, SSN, Email, Phone).
         * Verify tokenization toggle and audit trail table.
       - Statically inspect `src/components/Ribbon.jsx` and `src/App.jsx`:
         * Verify `'workflows'` and `'governance'` exist in Ribbon tabs.
         * Verify `App.jsx` imports `WorkflowsStudio`, `GovernancePanel`, `ReceiptsModal`.
         * Verify `App.jsx` conditionally renders each component when `activeModule` matches.
    2. Execute test suite with `node tests/ui_components.test.js`.
    3. Run `npm run build` (Vite) to verify zero JSX parsing errors, zero missing import errors, and successful build bundling.

    AVOID: Tautological tests that pass without verifying actual component contents and exports.
    USE: Exact assertion checks and the real `npm run build` command for empirical verification.
  </action>
  <verify>
    node tests/ui_components.test.js && npm run build
  </verify>
  <done>
    tests/ui_components.test.js passes all assertions with exit code 0 and npm run build compiles the frontend with zero bundle errors.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `src/components/WorkflowsStudio.jsx` provides directory dropzone, schema divergence viewer, reconciliation HUD, and historical workflows
- [ ] `src/components/ReceiptsModal.jsx` displays input/code/output SHA-256 hashes, HMAC verification status, Bessel/LeakGuard badges, and JSON/HTML downloads
- [ ] `src/components/GovernancePanel.jsx` displays PII scanner controls (Luhn/Verhoeff/PAN/SSN), tokenization toggle, and audit log table
- [ ] `src/components/Ribbon.jsx` has `workflows` and `governance` tabs, and quick action receipt button
- [ ] `src/App.jsx` routes to `workflows` and `governance` modules and mounts `ReceiptsModal`
- [ ] `tests/ui_components.test.js` passes and `npm run build` compiles cleanly

## Success Criteria
- [ ] All 3 tasks verified passing with exit code 0
- [ ] Dark workstation styling applied consistently with zero visual clutter ("Zero Ghichpich")
- [ ] Zero regressions in existing workspace tabs and capabilities
