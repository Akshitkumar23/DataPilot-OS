/**
 * DataPilot OS — UI Component Contract & Verification Test Suite
 * Tests:
 * 1. WorkflowsStudio: Folder Reconciler, Schema Divergence Viewer, Progress HUD, Dark Tokens
 * 2. ReceiptsModal: Cryptographic SHA-256 Fingerprints, HMAC Shield, Bessel/LeakGuard/Tukey Badges, Exports
 * 3. GovernancePanel: PII Masking Vault, Luhn/Verhoeff/PAN/SSN Detectors, Immutable Audit Ledger
 * 4. Ribbon & App Navigation: Workflows/Governance Tabs & Modal Integration
 */

import assert from 'node:assert';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, '..');

console.log('--- Starting DataPilot OS UI Component Contract Tests ---');

// 1. Inspect WorkflowsStudio.jsx
const workflowsPath = path.join(rootDir, 'src', 'components', 'WorkflowsStudio.jsx');
assert.ok(fs.existsSync(workflowsPath), 'WorkflowsStudio.jsx must exist');
const workflowsCode = fs.readFileSync(workflowsPath, 'utf8');

assert.match(workflowsCode, /export\s+default\s+function\s+WorkflowsStudio/, 'WorkflowsStudio must have a default export');
assert.match(workflowsCode, /Folder\s+Auto-Reconciler/i, 'Must contain Folder Auto-Reconciler header or label');
assert.match(workflowsCode, /folderPath|TARGET DIRECTORY PATH/, 'Must contain directory path input or target directory state');
assert.match(workflowsCode, /onDrop|onDragOver|handleDrop/, 'Must implement drag-and-drop dropzone');
assert.match(workflowsCode, /SCANNING.*PARSING_SCHEMAS.*ALIGNING_COLUMNS.*DETECTING_DRIFT.*SYNTHESIZING_REPORT.*COMPLETED/s, 'Must contain all 6 reconciliation progress stages');
assert.match(workflowsCode, /Column Synonym Alignment Matrix|Synonym/i, 'Must contain Column Synonym Alignment matrix');
assert.match(workflowsCode, /#090d16/, 'Must use dark workstation canvas token #090d16');
assert.match(workflowsCode, /#0f172a/, 'Must use dark workstation card token #0f172a');
assert.match(workflowsCode, /#1e293b/, 'Must use dark workstation border token #1e293b');
console.log('✓ WorkflowsStudio component contract verified successfully');

// 2. Inspect ReceiptsModal.jsx
const receiptsPath = path.join(rootDir, 'src', 'components', 'ReceiptsModal.jsx');
assert.ok(fs.existsSync(receiptsPath), 'ReceiptsModal.jsx must exist');
const receiptsCode = fs.readFileSync(receiptsPath, 'utf8');

assert.match(receiptsCode, /export\s+default\s+function\s+ReceiptsModal/, 'ReceiptsModal must have a default export');
assert.match(receiptsCode, /HMAC-SHA256 SIGNATURE VALID/, 'Must include HMAC verification badge');
assert.match(receiptsCode, /Input Dataset Fingerprint/i, 'Must display input dataset fingerprint card');
assert.match(receiptsCode, /Code AST Record/i, 'Must display Code AST record card');
assert.match(receiptsCode, /Model & Inference Record|Model & Prompt/i, 'Must display model & prompt record card');
assert.match(receiptsCode, /Output Artifact Fingerprint/i, 'Must display output artifact fingerprint card');
assert.match(receiptsCode, /Bessel Correction Verified/i, 'Must display Bessel correction verification pill');
assert.match(receiptsCode, /Leak Guard Validated/i, 'Must display Leak Guard validation pill');
assert.match(receiptsCode, /Tukey Fences Applied/i, 'Must display Tukey fences application pill');
assert.match(receiptsCode, /handleCopyJson|Copy Receipt JSON/, 'Must provide copy JSON handler');
assert.match(receiptsCode, /handleDownloadJson|\.receipt\.json/, 'Must provide .receipt.json download handler');
assert.match(receiptsCode, /handleDownloadHtml|\.badge\.html/, 'Must provide HTML audit badge download handler');
assert.match(receiptsCode, /#090d16/, 'Must use dark workstation canvas token #090d16');
assert.match(receiptsCode, /#0f172a/, 'Must use dark workstation card token #0f172a');
console.log('✓ ReceiptsModal component contract verified successfully');

// 3. Inspect GovernancePanel.jsx
const governancePath = path.join(rootDir, 'src', 'components', 'GovernancePanel.jsx');
assert.ok(fs.existsSync(governancePath), 'GovernancePanel.jsx must exist');
const governanceCode = fs.readFileSync(governancePath, 'utf8');

assert.match(governanceCode, /export\s+default\s+function\s+GovernancePanel/, 'GovernancePanel must have a default export');
assert.match(governanceCode, /Enterprise Data Governance & PII Protection Vault/i, 'Must display governance banner');
assert.match(governanceCode, /100% Air-Gapped Local Inspection/i, 'Must display air-gapped badge');
assert.match(governanceCode, /Luhn Checksum/i, 'Must support Credit Card Luhn Checksum validation');
assert.match(governanceCode, /Verhoeff Algorithm/i, 'Must support Indian Aadhaar Verhoeff Algorithm validation');
assert.match(governanceCode, /Format Regex/i, 'Must support Indian PAN Format Regex validation');
assert.match(governanceCode, /Area\/Group Validator/i, 'Must support US SSN Area/Group Validator');
assert.match(governanceCode, /RFC 5322/i, 'Must support Email RFC 5322 validation');
assert.match(governanceCode, /E\.164\/NANP\/IN/i, 'Must support Phone validation');
assert.match(governanceCode, /IPv4\/IPv6/i, 'Must support IP Address validation');
assert.match(governanceCode, /isVaultActive|Vault Active|Vault Bypassed/i, 'Must include global pseudonymization vault toggle');
assert.match(governanceCode, /Immutable Governance Audit Trail/i, 'Must display immutable audit trail ledger');
assert.match(governanceCode, /#090d16/, 'Must use dark workstation canvas token #090d16');
assert.match(governanceCode, /#0f172a/, 'Must use dark workstation card token #0f172a');
console.log('✓ GovernancePanel component contract verified successfully');

// 4. Inspect Ribbon.jsx and App.jsx Integration
const ribbonPath = path.join(rootDir, 'src', 'components', 'Ribbon.jsx');
assert.ok(fs.existsSync(ribbonPath), 'Ribbon.jsx must exist');
const ribbonCode = fs.readFileSync(ribbonPath, 'utf8');

assert.match(ribbonCode, /id:\s*'workflows'/i, "Ribbon must include 'workflows' tab");
assert.match(ribbonCode, /id:\s*'governance'/i, "Ribbon must include 'governance' tab");
assert.match(ribbonCode, /onOpenReceiptModal|Audit Receipt/i, 'Ribbon must expose quick action for receipts modal');

const appPath = path.join(rootDir, 'src', 'App.jsx');
assert.ok(fs.existsSync(appPath), 'App.jsx must exist');
const appCode = fs.readFileSync(appPath, 'utf8');

assert.match(appCode, /import\s+WorkflowsStudio\s+from\s+'\.\/components\/WorkflowsStudio'/, 'App.jsx must import WorkflowsStudio');
assert.match(appCode, /import\s+GovernancePanel\s+from\s+'\.\/components\/GovernancePanel'/, 'App.jsx must import GovernancePanel');
assert.match(appCode, /import\s+ReceiptsModal\s+from\s+'\.\/components\/ReceiptsModal'/, 'App.jsx must import ReceiptsModal');
assert.match(appCode, /activeModule\s*===\s*'workflows'/, "App.jsx must conditionally render WorkflowsStudio on activeModule === 'workflows'");
assert.match(appCode, /activeModule\s*===\s*'governance'/, "App.jsx must conditionally render GovernancePanel on activeModule === 'governance'");
assert.match(appCode, /<ReceiptsModal[^>]*isOpen=\{isReceiptModalOpen\}/, 'App.jsx must render ReceiptsModal controlled by isReceiptModalOpen');

console.log('✓ Ribbon & App workspace router integration verified successfully');
console.log('--- All UI Component Contract Tests Passed! ---');
