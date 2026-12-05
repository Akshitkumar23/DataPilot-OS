/**
 * DataPilot OS — TitleBar, Ribbon & TerminalHUD Integration Test Suite (Phase 27)
 * Tests:
 * 1. TitleBar: Branding, Live Dataset Pill, Theme Switcher, Electron Window Controls, WebkitAppRegion drag/no-drag
 * 2. Ribbon: Open Data dropdown, Database modal trigger, Audit Receipts trigger, Code & SQL trigger
 * 3. Home: legacy status footer stays removed
 * 4. TerminalHUD: Cryptographic Execution Receipt badges, PII token protection warnings, onViewReceipt callback invocation
 */

import assert from 'node:assert';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, '..');

console.log('--- Starting DataPilot OS TitleBar, Ribbon & HUD Integration Tests ---');

// Confirm legacy Header.jsx remains purged
const legacyHeaderPath = path.join(rootDir, 'src', 'components', 'Header.jsx');
assert.ok(!fs.existsSync(legacyHeaderPath), 'Legacy Header.jsx must remain removed in Phase 20+ architecture');

// 1. Inspect TitleBar.jsx
const titleBarPath = path.join(rootDir, 'src', 'components', 'TitleBar.jsx');
assert.ok(fs.existsSync(titleBarPath), 'src/components/TitleBar.jsx must exist');
const titleBarCode = fs.readFileSync(titleBarPath, 'utf8');

assert.match(titleBarCode, /export\s+default\s+function\s+TitleBar/, 'TitleBar must have a default export');
assert.match(titleBarCode, /datasetName/, 'TitleBar must accept datasetName prop');
assert.match(titleBarCode, /rowCount/, 'TitleBar must accept rowCount prop');
assert.match(titleBarCode, /colCount/, 'TitleBar must accept colCount prop');
assert.match(titleBarCode, /onOpenFile/, 'TitleBar must support onOpenFile callback');
assert.match(titleBarCode, /onToggleTheme/, 'TitleBar must support theme switcher callback');
assert.match(titleBarCode, /onNavigateHome/, 'TitleBar must support onNavigateHome callback');
assert.match(titleBarCode, /DataPilot/, 'TitleBar must render DataPilot branding');
assert.match(titleBarCode, /No Dataset Loaded — Click to Open/, 'TitleBar must render empty dataset prompt');
assert.match(titleBarCode, /handleTogglePin/, 'TitleBar must expose always-on-top pin control');
assert.match(titleBarCode, /handleMinimize/, 'TitleBar must expose minimize control');
assert.match(titleBarCode, /handleMaximize/, 'TitleBar must expose maximize/restore control');
assert.match(titleBarCode, /handleClose/, 'TitleBar must expose close control');
assert.match(titleBarCode, /WebkitAppRegion:\s*['"]drag['"]/, 'TitleBar must configure Electron drag region');
const noDragMatches = (titleBarCode.match(/WebkitAppRegion:\s*['"]no-drag['"]/g) || []).length;
assert.ok(noDragMatches >= 4, `Expected at least 4 WebkitAppRegion: 'no-drag' occurrences in TitleBar, found ${noDragMatches}`);
console.log('✓ TitleBar branding, dataset context, controls, and drag regions verified');

// 2. Inspect Ribbon.jsx action triggers
const ribbonPath = path.join(rootDir, 'src', 'components', 'Ribbon.jsx');
assert.ok(fs.existsSync(ribbonPath), 'src/components/Ribbon.jsx must exist');
const ribbonCode = fs.readFileSync(ribbonPath, 'utf8');

assert.match(ribbonCode, /export\s+default\s+function\s+Ribbon/, 'Ribbon must have a default export');
assert.match(ribbonCode, /WebkitAppRegion:\s*['"]no-drag['"]/, 'Ribbon must mark app region as no-drag');
assert.match(ribbonCode, /Open Data/, 'Ribbon must render Open Data trigger');
assert.match(ribbonCode, /Audit Receipts/, 'Ribbon must render Audit Receipts trigger');
assert.match(ribbonCode, /onOpenReceiptModal/, 'Ribbon must wire onOpenReceiptModal callback');
assert.match(ribbonCode, /Code & SQL/, 'Ribbon must render Code & SQL quick action');
console.log('✓ Ribbon shell actions and receipt modal trigger verified');

// 3. Confirm the Home footer status UI is no longer mounted
const appPath = path.join(rootDir, 'src', 'App.jsx');
const appCode = fs.readFileSync(appPath, 'utf8');
assert.doesNotMatch(appCode, /import\s+StatusBar\b/, 'App must not import the removed StatusBar footer');
assert.doesNotMatch(appCode, /<StatusBar\b/, 'App must not render the removed StatusBar footer');
for (const removedLabel of ['DataPilot OS Ready', '100% Air-Gapped', 'RAM:', 'Disk Spilling']) {
  assert.ok(!appCode.includes(removedLabel), `App must not render removed footer label: ${removedLabel}`);
}
console.log('✓ Removed Home status footer stays unmounted');

// 4. Inspect TerminalHUD.jsx
const hudPath = path.join(rootDir, 'src', 'components', 'TerminalHUD.jsx');
assert.ok(fs.existsSync(hudPath), 'src/components/TerminalHUD.jsx must exist');
const hudCode = fs.readFileSync(hudPath, 'utf8');

assert.match(hudCode, /export\s+default\s+function\s+TerminalHUD/, 'TerminalHUD must have a default export');
assert.match(hudCode, /onViewReceipt/, 'TerminalHUD must accept onViewReceipt callback prop');
assert.match(hudCode, /HMAC-OK|Receipt:/, 'TerminalHUD must display cryptographic execution receipt badge');
assert.match(hudCode, /🛡️\s*PII\s*Tokens\s*Protected|PII_/, 'TerminalHUD must display PII token protection badge when tokens detected');
console.log('✓ TerminalHUD execution receipt badge and PII alerts verified');

console.log('--- All TitleBar, Ribbon & HUD Integration Tests Passed! ---');
