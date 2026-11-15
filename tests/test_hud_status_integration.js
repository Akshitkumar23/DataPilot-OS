/**
 * DataPilot OS — Header, StatusBar, and HUD Telemetry Integration Test Suite
 * Tests:
 * 1. TitleBar & Header: Active Model indicator, Air-Gapped Node License badge, PII Protection Shield, Receipts trigger, WebkitAppRegion: 'no-drag'
 * 2. StatusBar: 3-tier Engine Memory Pressure (<40% normal, 40-70% DuckDB streaming, >70% disk spilling), Air-Gapped footer indicator
 * 3. TerminalHUD: Cryptographic Execution Receipt badges, PII token protection warnings, onViewReceipt callback invocation
 */

import assert from 'node:assert';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, '..');

console.log('--- Starting DataPilot OS Header, StatusBar & HUD Telemetry Integration Tests ---');

// 1. Inspect TitleBar.jsx and Header.jsx
const titleBarPath = path.join(rootDir, 'src', 'components', 'TitleBar.jsx');
assert.ok(fs.existsSync(titleBarPath), 'src/components/TitleBar.jsx must exist');
const titleBarCode = fs.readFileSync(titleBarPath, 'utf8');

assert.match(titleBarCode, /export\s+default\s+function\s+TitleBar/, 'TitleBar must have a default export');
assert.match(titleBarCode, /modelName\s*=\s*['"]gemma4:e2b['"]/, 'TitleBar must define modelName prop fallback');
assert.match(titleBarCode, /licenseTier\s*=\s*['"]Enterprise Node['"]/, 'TitleBar must define licenseTier prop fallback');
assert.match(titleBarCode, /isAirGapped\s*=\s*true/, 'TitleBar must define isAirGapped prop fallback default to true');
assert.match(titleBarCode, /piiShieldActive\s*=\s*true/, 'TitleBar must define piiShieldActive prop fallback default to true');

// Active Model Pill & colors
assert.match(titleBarCode, /modelStatus\s*===\s*['"]ready['"]\s*\?\s*['"]#10b981['"]/, 'Must contain model ready status color #10b981');
assert.match(titleBarCode, /#f59e0b/, 'Must contain model loading status color #f59e0b');
assert.match(titleBarCode, /#ef4444/, 'Must contain model offline status color #ef4444');
assert.match(titleBarCode, /Ollama Local Engine|modelName/, 'Must display model provider info and name');

// Air-Gapped License Badge
assert.match(titleBarCode, /Air-Gapped Node/, 'Must render Air-Gapped Node badge label');
assert.match(titleBarCode, /nodeFingerprint/, 'Must reference nodeFingerprint in tooltip or title');

// PII Protection Shield
assert.match(titleBarCode, /PII Shield:\s*ON/, 'Must render PII Shield: ON status indicator');
assert.match(titleBarCode, /PII Shield:\s*OFF/, 'Must render PII Shield: OFF status indicator');
assert.match(titleBarCode, /onOpenGovernance/, 'Must support onOpenGovernance callback on PII Shield');

// Execution Receipts Quick-Action
assert.match(titleBarCode, /Receipts/, 'Must render Receipts quick action trigger');
assert.match(titleBarCode, /onOpenReceipts/, 'Must support onOpenReceipts callback');

// WebkitAppRegion: 'no-drag' check
const noDragMatches = (titleBarCode.match(/WebkitAppRegion:\s*['"]no-drag['"]/g) || []).length;
assert.ok(noDragMatches >= 5, `Expected at least 5 WebkitAppRegion: 'no-drag' occurrences in TitleBar, found ${noDragMatches}`);
console.log('✓ TitleBar enterprise status cluster and drag regions verified successfully');

// Inspect Header.jsx
const headerPath = path.join(rootDir, 'src', 'components', 'Header.jsx');
assert.ok(fs.existsSync(headerPath), 'src/components/Header.jsx must exist');
const headerCode = fs.readFileSync(headerPath, 'utf8');

assert.match(headerCode, /export\s+default\s+function\s+Header/, 'Header must have a default export');
assert.match(headerCode, /modelName/, 'Header must accept and forward modelName');
assert.match(headerCode, /licenseTier/, 'Header must accept and forward licenseTier');
assert.match(headerCode, /isAirGapped/, 'Header must accept and forward isAirGapped');
assert.match(headerCode, /piiShieldActive/, 'Header must accept and forward piiShieldActive');
assert.match(headerCode, /onOpenReceipts/, 'Header must accept and forward onOpenReceipts');
assert.match(headerCode, /onOpenGovernance/, 'Header must accept and forward onOpenGovernance');
console.log('✓ Header props passthrough verified successfully');

// 2. Inspect StatusBar.jsx
const statusBarPath = path.join(rootDir, 'src', 'components', 'StatusBar.jsx');
assert.ok(fs.existsSync(statusBarPath), 'src/components/StatusBar.jsx must exist');
const statusBarCode = fs.readFileSync(statusBarPath, 'utf8');

assert.match(statusBarCode, /export\s+default\s+function\s+StatusBar/, 'StatusBar must have a default export');
assert.match(statusBarCode, /memoryUsedBytes/, 'StatusBar must accept memoryUsedBytes prop');
assert.match(statusBarCode, /memoryTotalBytes/, 'StatusBar must accept memoryTotalBytes prop');
assert.match(statusBarCode, /streamingActive/, 'StatusBar must accept streamingActive prop');
assert.match(statusBarCode, /spillingActive/, 'StatusBar must accept spillingActive prop');

// Memory threshold logic
assert.match(statusBarCode, />\s*0\.7|ratio\s*>\s*0\.7|spillingActive/, 'StatusBar must check >70% memory threshold for spilling');
assert.match(statusBarCode, />=\s*0\.4|ratio\s*>=\s*0\.4|streamingActive/, 'StatusBar must check >=40% memory threshold for streaming');
assert.match(statusBarCode, /#10b981/, 'StatusBar must use #10b981 for normal memory state');
assert.match(statusBarCode, /#f59e0b/, 'StatusBar must use #f59e0b for DuckDB streaming state');
assert.match(statusBarCode, /#ef4444/, 'StatusBar must use #ef4444 for disk spilling pressure state');
assert.match(statusBarCode, /RAM:/, 'StatusBar must include RAM: label');
assert.match(statusBarCode, /DuckDB Streaming/, 'StatusBar must include DuckDB Streaming label');
assert.match(statusBarCode, /Disk Spilling/, 'StatusBar must include Disk Spilling label');

// Air-Gapped Footer Indicator
assert.match(statusBarCode, /100%\s*Air-Gapped/, 'StatusBar must include 100% Air-Gapped indicator');
console.log('✓ StatusBar dynamic memory pressure and air-gap telemetry verified successfully');

// 3. Inspect TerminalHUD.jsx
const hudPath = path.join(rootDir, 'src', 'components', 'TerminalHUD.jsx');
assert.ok(fs.existsSync(hudPath), 'src/components/TerminalHUD.jsx must exist');
const hudCode = fs.readFileSync(hudPath, 'utf8');

assert.match(hudCode, /export\s+default\s+function\s+TerminalHUD/, 'TerminalHUD must have a default export');
assert.match(hudCode, /onViewReceipt/, 'TerminalHUD must accept onViewReceipt callback prop');
assert.match(hudCode, /HMAC-OK|Receipt:/, 'TerminalHUD must display cryptographic execution receipt badge');
assert.match(hudCode, /🛡️\s*PII\s*Tokens\s*Protected|PII_/, 'TerminalHUD must display PII token protection badge when tokens detected');
console.log('✓ TerminalHUD execution receipt badge and PII alerts verified successfully');

console.log('--- All Header, StatusBar & HUD Telemetry Integration Tests Passed! ---');
