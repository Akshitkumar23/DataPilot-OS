---
phase: 14
plan: 2
wave: 2
depends_on:
  - "1"
files_modified:
  - src/components/TitleBar.jsx
  - src/components/Header.jsx
  - src/components/StatusBar.jsx
  - src/components/TerminalHUD.jsx
  - tests/test_hud_status_integration.js
autonomous: true
gap_closure: false

must_haves:
  truths:
    - "TitleBar and Header render enterprise workstation status indicators: Active Model indicator, Air-Gapped Node License badge, PII Protection Shield, and Receipts quick-action trigger"
    - "StatusBar renders dynamic Engine Memory footprint with 3-tier color-coded pressure thresholds (<40% normal, 40-70% DuckDB streaming, >70% disk spilling) and Air-Gapped Node status"
    - "TerminalHUD renders cryptographic execution receipt badge and PII token protection warnings on completed execution blocks"
    - "All interactive title bar and HUD controls explicitly set WebkitAppRegion: 'no-drag' to guarantee full clickability in Electron"
    - "Automated HUD status integration test suite and Vite production build pass with exit code 0"
  artifacts:
    - "src/components/TitleBar.jsx updated with enterprise status cluster"
    - "src/components/Header.jsx updated to pass system status props"
    - "src/components/StatusBar.jsx updated with dynamic memory pressure and air-gap indicators"
    - "src/components/TerminalHUD.jsx updated with cryptographic receipt badges"
    - "tests/test_hud_status_integration.js exists and passes with node"
---

# Plan 14.2: Header & HUD System Status Integration

## Objective
Upgrade the top-bar (`src/components/TitleBar.jsx`, `src/components/Header.jsx`), bottom status bar (`src/components/StatusBar.jsx`), and interactive terminal execution HUD (`src/components/TerminalHUD.jsx`) with real-time enterprise system health telemetry. This equips DataPilot OS with instant visual visibility into: (1) Active Model & provider readiness, (2) Air-Gapped Node License validity & offline isolation shield, (3) PII Protection Shield status, (4) Dynamic Engine Memory pressure thresholds (<40% normal, 40-70% DuckDB streaming, >70% disk spilling), and (5) Cryptographic Execution Receipt badges directly on code execution blocks. Verify integration with an automated test suite (`tests/test_hud_status_integration.js`) and Vite production build.

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 1: Receipts, Pillar 2: Governance/PII, Pillar 3: Memory Guard, Pillar 4: Licensing, Pillar 7: Dark Workstation UI)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 14: Header & HUD System Status Integration)
- [.gsd/phases/14/1-PLAN.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/phases/14/1-PLAN.md) (WorkflowsStudio, GovernancePanel, and ReceiptsModal)
- [src/components/TitleBar.jsx](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/components/TitleBar.jsx) (Top-bar branding, dataset pill, and window controls)
- [src/components/Header.jsx](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/components/Header.jsx) (TitleBar & Ribbon wrapper)
- [src/components/StatusBar.jsx](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/components/StatusBar.jsx) (Bottom footer telemetry bar)
- [src/components/TerminalHUD.jsx](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/components/TerminalHUD.jsx) (Python/SQL code execution blocks & output HUD)

## Tasks

<task type="auto">
  <name>Upgrade TitleBar.jsx and Header.jsx with Enterprise Workstation Status Cluster</name>
  <files>
    src/components/TitleBar.jsx
    src/components/Header.jsx
  </files>
  <action>
    Enhance `src/components/TitleBar.jsx` and `src/components/Header.jsx` to render the enterprise workstation status indicators in the top bar.

    Steps:
    1. Update `src/components/TitleBar.jsx`:
       - Add props for system status with robust defaults:
         * `modelName` (default: `'gemma4:e2b'`), `modelStatus` (`'ready'` | `'loading'` | `'offline'`)
         * `licenseTier` (default: `'Enterprise Node'`), `nodeFingerprint` (default: `'DPNODE-4f8a9b'`), `isAirGapped` (default: `true`)
         * `piiShieldActive` (default: `true`), `detectedPiiCount` (default: `0`)
         * `onOpenReceipts` (callback to open ReceiptsModal)
         * `onOpenGovernance` (callback to switch to governance module)
         * `onOpenModelSettings` (callback)
       - Build the Status Indicators Cluster (placed between the active dataset pill and window control buttons):
         * **Active Model Pill**:
           - Lucide `Cpu` or `Sparkles` icon with model name (e.g. `gemma4:e2b`).
           - Status indicator dot: Green (`#10b981`) for connected/ready, Yellow (`#f59e0b`) for loading, Red (`#ef4444`) for offline.
           - Clickable with tooltip showing provider info (`Ollama Local Engine` or configured provider).
         * **Air-Gapped Node License Badge**:
           - Lucide `Lock` or `ShieldCheck` icon with label `Air-Gapped Node` (or `Enterprise`).
           - Tooltip displaying hardware node ID, 100% offline status, and zero cloud telemetry confirmation.
         * **PII Protection Shield**:
           - Lucide `Shield` / `ShieldAlert` icon with label `PII Shield: ON` (Green `#10b981`) or `OFF` (Amber `#f59e0b`).
           - Clicking triggers `onOpenGovernance` to navigate to Governance tab.
         * **Execution Receipts Quick-Action**:
           - Lucide `FileCheck2` or `ScrollText` icon with label `Receipts`.
           - Clicking triggers `onOpenReceipts` to open `ReceiptsModal`.
       - Window Drag Safety:
         * Ensure all interactive status badges, buttons, and pills have style `{ WebkitAppRegion: 'no-drag' }` so clicks are never intercepted as window drag events in Electron.
       - Workstation styling:
         * Background `#0a0e0c` / `#0f172a`, border-bottom `1px solid #1e293b`, text `#f8fafc`. Clean, uncluttered layout ("Zero Ghichpich").

    2. Update `src/components/Header.jsx`:
       - Pass through all system status props (`modelName`, `modelStatus`, `licenseTier`, `nodeFingerprint`, `isAirGapped`, `piiShieldActive`, `detectedPiiCount`, `onOpenReceipts`, `onOpenGovernance`) from parent down to `TitleBar`.

    AVOID: Overcrowding the title bar; collapse pill labels to icons with tooltips if window width is narrow.
    USE: High-contrast badges with subtle background tints (`rgba(16, 185, 129, 0.12)`, `rgba(56, 189, 248, 0.12)`).
  </action>
  <verify>
    node -e "import('./src/components/TitleBar.jsx').then(() => import('./src/components/Header.jsx')).then(() => console.log('TitleBar and Header imports valid'))"
  </verify>
  <done>
    TitleBar renders the enterprise status cluster (Active Model, Air-Gapped Node License, PII Shield, Receipts trigger) with no-drag interactivity, and Header cleanly forwards props.
  </done>
</task>

<task type="auto">
  <name>Upgrade StatusBar.jsx and TerminalHUD.jsx with Memory Pressure HUD & Execution Receipt Badges</name>
  <files>
    src/components/StatusBar.jsx
    src/components/TerminalHUD.jsx
  </files>
  <action>
    Enhance `src/components/StatusBar.jsx` and `src/components/TerminalHUD.jsx` with dynamic memory pressure monitoring and cryptographic receipt telemetry.

    Steps:
    1. Update `src/components/StatusBar.jsx`:
       - Add props with robust defaults:
         * `memoryUsedBytes` (number, default: `1.2 * 1024 * 1024 * 1024`), `memoryTotalBytes` (number, default: `16 * 1024 * 1024 * 1024`)
         * `streamingActive` (boolean, default: `false`)
         * `spillingActive` (boolean, default: `false`)
         * `isAirGapped` (boolean, default: `true`)
       - Implement Dynamic Engine Memory Indicator:
         * Calculate usage percentage: `ratio = memoryUsedBytes / memoryTotalBytes`.
         * Apply 3-tier color coding:
           - Normal (< 40% RAM): Green text (`#10b981`), label `RAM: X.X GB / Y.Y GB`
           - Streaming Mode (40% - 70% RAM or `streamingActive`): Amber text (`#f59e0b`), label `RAM: X.X GB (DuckDB Streaming)`
           - Disk Spilling Pressure (> 70% RAM or `spillingActive`): Red text (`#ef4444`), label `RAM: X.X GB (Disk Spilling)`
         * Add Activity/Gauge icon next to memory indicator.
       - Implement Air-Gapped Node status indicator in footer:
         * Network-off / Lock icon with label `100% Air-Gapped`.
       - Preserve existing status bar items (backend connection status, dataset name, row count x col count, null cols warning, active module).

    2. Update `src/components/TerminalHUD.jsx`:
       - Accept `onViewReceipt` callback prop.
       - On completed execution blocks (`item.executionState === 'SUCCEEDED'` or successful python run):
         * Display cryptographic execution receipt badge: `[Receipt: #{item.receiptId || item.id} 🛡️ HMAC-OK]`.
         * Clicking the badge triggers `onViewReceipt(item.receipt || { id: item.id, code: item.code })`.
       - Add execution telemetry indicators:
         * Memory delta badge if available (e.g. `+18 MB RAM`).
         * PII Protection warning: If execution code or output contains tokenized patterns (e.g. `PII_`), display an amber shield badge: `🛡️ PII Tokens Protected`.

    AVOID: Layout shift when status items update; use flex layout with fixed min-widths and ellipsis truncation.
    USE: Semantic colors (`#10b981` success, `#f59e0b` warning/streaming, `#ef4444` danger/spilling) matching DataPilot tokens.
  </action>
  <verify>
    node -e "import('./src/components/StatusBar.jsx').then(() => import('./src/components/TerminalHUD.jsx')).then(() => console.log('StatusBar and TerminalHUD imports valid'))"
  </verify>
  <done>
    StatusBar displays 3-tier memory pressure and air-gap node status, and TerminalHUD displays cryptographic receipt badges and PII token protection indicators on completed execution blocks.
  </done>
</task>

<task type="auto">
  <name>Create Automated HUD Status Integration Test Suite and Verify Production Build</name>
  <files>
    tests/test_hud_status_integration.js
  </files>
  <action>
    Create `tests/test_hud_status_integration.js` using Node.js standard assertions (`node:assert`) to test status indicators, prop fallbacks, drag region safety, and production build compilation.

    Steps:
    1. Create `tests/test_hud_status_integration.js`:
       - Statically inspect `src/components/TitleBar.jsx` and `src/components/Header.jsx`:
         * Verify default export and prop fallback defaults for `modelName`, `licenseTier`, `piiShieldActive`.
         * Verify presence of Active Model Indicator, Air-Gapped License Badge, PII Protection Shield, and Receipts button.
         * Verify `WebkitAppRegion: 'no-drag'` is applied to all interactive controls and status pills.
       - Statically inspect `src/components/StatusBar.jsx`:
         * Verify default export and memory threshold logic (40% streaming threshold, 70% disk spilling threshold).
         * Verify memory pressure color variables (`#10b981`, `#f59e0b`, `#ef4444`).
         * Verify Air-Gapped node status indicator in footer.
       - Statically inspect `src/components/TerminalHUD.jsx`:
         * Verify execution receipt badge display and `onViewReceipt` callback invocation.
         * Verify PII token protection indicator when tokens are detected.
    2. Run test suite: `node tests/test_hud_status_integration.js`.
    3. Run full Vite production build: `npm run build`.

    AVOID: Blindly assuming UI components won't break Vite bundling; enforce full `npm run build` execution.
    USE: Node assert checks and real build compilation output for complete verification.
  </action>
  <verify>
    node tests/test_hud_status_integration.js && npm run build
  </verify>
  <done>
    tests/test_hud_status_integration.js passes 100% of assertion checks and npm run build compiles the entire application with zero errors.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `src/components/TitleBar.jsx` and `Header.jsx` render Active Model, Air-Gapped License, PII Shield, and Receipts button
- [ ] All interactive elements in TitleBar have `WebkitAppRegion: 'no-drag'`
- [ ] `src/components/StatusBar.jsx` renders dynamic memory pressure (<40% normal, 40-70% streaming, >70% spilling) and Air-Gapped indicator
- [ ] `src/components/TerminalHUD.jsx` renders cryptographic receipt badge and PII protection alerts
- [ ] `tests/test_hud_status_integration.js` passes with exit code 0
- [ ] `npm run build` produces a production bundle with zero compilation errors

## Success Criteria
- [ ] All 3 tasks verified passing with exit code 0
- [ ] Real-time system health telemetry fully visible across desktop shell
- [ ] Zero regressions in existing UI navigation or Electron window controls
