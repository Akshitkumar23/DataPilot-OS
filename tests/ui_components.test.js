/**
 * DataPilot OS — UI Component Contract & Verification Test Suite (Phase 20–24)
 * Tests:
 * 1. Phase 20 Consolidation: Purged legacy components stay removed
 * 2. Ribbon & ReceiptsModal: 9-tab workstation shell, Open Data, Audit Receipts, HMAC-SHA256 verification
 * 3. AICoPilot & ReportingStudio: Plan/Act modes, Electron-safe iframe print, evidence error handling
 * 4. Wave 1 Component Fixes: SqlStudio, DBConnectionModal, CodePanel, OperationPanel, DataScienceStudio, ResultPanel, IntentPanel
 * 5. App.jsx Shell Integration
 */

import assert from 'node:assert';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, '..');
const readComponent = (name) => {
  const filePath = path.join(rootDir, 'src', 'components', name);
  assert.ok(fs.existsSync(filePath), `${name} must exist`);
  return fs.readFileSync(filePath, 'utf8');
};

console.log('--- Starting DataPilot OS UI Component Contract Tests ---');

// 1. Verify Phase 20 Purged Dead Components remain absent
for (const legacyFile of ['WorkflowsStudio.jsx', 'GovernancePanel.jsx', 'Header.jsx']) {
  const legacyPath = path.join(rootDir, 'src', 'components', legacyFile);
  assert.ok(!fs.existsSync(legacyPath), `${legacyFile} was purged in Phase 20 and must not exist`);
}
console.log('✓ Phase 20 dead component purge confirmed');

// 2. Inspect Ribbon.jsx
const ribbonCode = readComponent('Ribbon.jsx');
assert.match(ribbonCode, /export\s+default\s+function\s+Ribbon/, 'Ribbon must have a default export');
for (const tabId of ['home', 'preview', 'connect', 'clean', 'transform', 'stats', 'ml', 'reports', 'code']) {
  assert.match(ribbonCode, new RegExp(`id:\\s*'${tabId}'`), `Ribbon must include '${tabId}' tab`);
}
assert.doesNotMatch(ribbonCode, /tab\.id\s*===\s*'report'/, 'Ribbon must not contain dead tab.id === "report" check');
assert.match(ribbonCode, /Open Data/, 'Ribbon must expose Open Data menu');
assert.match(ribbonCode, /onOpenFile/, 'Ribbon must wire onOpenFile');
assert.match(ribbonCode, /onOpenFolder/, 'Ribbon must wire onOpenFolder');
assert.match(ribbonCode, /onOpenDbModal/, 'Ribbon must wire onOpenDbModal');
assert.match(ribbonCode, /onOpenReceiptModal/, 'Ribbon must wire onOpenReceiptModal');
assert.match(ribbonCode, /Audit Receipts/, 'Ribbon must expose Audit Receipts quick action button');
console.log('✓ Ribbon 9-tab navigation & Audit Receipts contract verified');

// 3. Inspect ReceiptsModal.jsx
const receiptsCode = readComponent('ReceiptsModal.jsx');
assert.match(receiptsCode, /export\s+default\s+function\s+ReceiptsModal/, 'ReceiptsModal must have a default export');
assert.match(receiptsCode, /\/api\/receipts\/verify/, 'ReceiptsModal must verify receipt signature via backend');
assert.match(receiptsCode, /HMAC-SHA256 SIGNATURE VALID/, 'Must include HMAC verification badge');
assert.match(receiptsCode, /Input Dataset Fingerprint/i, 'Must display input dataset fingerprint card');
assert.match(receiptsCode, /Code AST Record/i, 'Must display Code AST record card');
assert.match(receiptsCode, /Model & Inference Record/i, 'Must display model & inference record card');
assert.match(receiptsCode, /Output Artifact Fingerprint/i, 'Must display output artifact fingerprint card');
assert.match(receiptsCode, /Bessel Correction Verified/i, 'Must display Bessel correction verification pill');
assert.match(receiptsCode, /Leak Guard Validated/i, 'Must display Leak Guard validation pill');
assert.match(receiptsCode, /Tukey Fences Applied/i, 'Must display Tukey fences application pill');
assert.match(receiptsCode, /handleCopyJson|Copy Receipt JSON/, 'Must provide copy JSON handler');
assert.match(receiptsCode, /handleDownloadJson|\.receipt\.json/, 'Must provide .receipt.json download handler');
assert.match(receiptsCode, /handleDownloadHtml|\.badge\.html/, 'Must provide HTML audit badge download handler');
assert.match(receiptsCode, /#090d16/, 'Must use dark workstation canvas token #090d16');
assert.match(receiptsCode, /#0f172a/, 'Must use dark workstation card token #0f172a');
console.log('✓ ReceiptsModal component contract verified');

// 4. Inspect AICoPilot.jsx
const copilotCode = readComponent('AICoPilot.jsx');
assert.match(copilotCode, /export\s+default\s+function\s+AICoPilot/, 'AICoPilot must have a default export');
assert.match(copilotCode, /\['plan',\s*'act'\]/, 'AICoPilot must expose Plan and Act mode toggle');
assert.doesNotMatch(copilotCode, /\['plan',\s*'act',\s*'[^']+'\]/, 'AICoPilot must keep ONLY the 2-mode (plan, act) toggle');
assert.doesNotMatch(copilotCode, /\bturbo\b/i, 'AICoPilot must not introduce a 3rd turbo mode');
assert.match(copilotCode, /Autonomous Act Mode \(Discover → Plan → Execute → Verify\)/, 'AICoPilot ACT mode button must expose autonomous workflow tooltip');
assert.match(copilotCode, /steps_updated/, 'AICoPilot must handle steps_updated SSE event');
assert.match(copilotCode, /msg\.steps/, 'AICoPilot must render dynamic msg.steps Task Plan block');
assert.match(copilotCode, /inspectData\.steps/, 'AICoPilot Inspect Result modal must render inspectData.steps');
assert.match(copilotCode, /subagent_started/, 'AICoPilot must handle subagent_started SSE event');
assert.match(copilotCode, /subagent_completed/, 'AICoPilot must handle subagent_completed SSE event');
assert.match(copilotCode, /subagent_failed/, 'AICoPilot must handle subagent_failed SSE event');
assert.match(copilotCode, /msg\.subagents/, 'AICoPilot must render parallel subagent worker chips');
assert.match(copilotCode, /clarification_required/, 'AICoPilot must handle clarification_required SSE event');
assert.match(copilotCode, /\/api\/copilot\/skills/, 'AICoPilot must integrate lazy /api/copilot/skills inspector');
assert.match(copilotCode, /\/api\/copilot\/plugins/, 'AICoPilot must integrate lazy /api/copilot/plugins inspector');
assert.match(copilotCode, /\/api\/copilot\/mcp\/servers/, 'AICoPilot must integrate lazy /api/copilot/mcp/servers inspector');
assert.match(copilotCode, /\/api\/copilot\/plugins\/\$\{encodeURIComponent\(pluginId\)\}\/toggle/, 'AICoPilot must support toggling plugins');
assert.match(copilotCode, /\/api\/copilot\/network-policy/, 'AICoPilot must integrate /api/copilot/network-policy');
assert.match(copilotCode, /\/api\/copilot\/tasks/, 'AICoPilot must integrate /api/copilot/tasks');
assert.doesNotMatch(copilotCode, /handleReadScreen/, 'AICoPilot must not contain dead Read Screen no-op');
assert.match(copilotCode, /if\s*\(!resignRes\.ok\)[\s\S]*?return;/, 'AICoPilot must return early if resign-approval fails');
assert.doesNotMatch(copilotCode, /aria-label=["']Skills & MCP Extensions["']/, 'AICoPilot must not expose the removed Skills & MCP control');
assert.doesNotMatch(copilotCode, /⚡ Skills & MCP/, 'AICoPilot must not render the removed Skills & MCP label');
assert.match(copilotCode, /aria-label=["']Access level["']/, 'AICoPilot must expose one composer access selector');
assert.match(copilotCode, /▣ Attach screen/, 'AICoPilot must keep the Attach screen action');
const runStreamCode = fs.readFileSync(path.join(rootDir, 'src', 'utils', 'runStreamClient.js'), 'utf8');
assert.match(runStreamCode, /steps_updated/, 'runStreamClient must track steps_updated');
assert.match(runStreamCode, /subagent_started/, 'runStreamClient must track subagent_started');
assert.match(runStreamCode, /clarification_required/, 'runStreamClient must track clarification_required');
assert.match(runStreamCode, /decision\s*===\s*'clarify'/, 'runStreamClient must preserve clarification metadata on clarify final events');
assert.match(copilotCode, /\/api\/chat/, 'AICoPilot must integrate with /api/chat');
assert.match(copilotCode, /ClarificationPrompt/, 'AICoPilot must render ClarificationPrompt for ambiguities');
assert.match(copilotCode, /Approve & Run in Act|Run in Act/, 'AICoPilot must support approving persisted plans in Act mode');
assert.doesNotMatch(copilotCode, />\s*Quick:\s*</i, 'AICoPilot must not render the removed Quick suggestion strip');
assert.match(copilotCode, /data-testid=["']copilot-composer-input["'][\s\S]*?data-testid=["']copilot-composer-toolbar["']/, 'AICoPilot composer must place prompt input above toolbar controls');
assert.match(copilotCode, /isCancelling/, 'AICoPilot must track isCancelling state');
assert.match(copilotCode, /\/api\/runs\/\$\{encodeURIComponent\(activeRunId\)\}\/cancel/, 'AICoPilot must post cancel to /api/runs/{run_id}/cancel');
assert.match(copilotCode, /type=\{isThinking\s*\?\s*['"]button['"]\s*:\s*['"]submit['"]\}/, 'AICoPilot submit button must switch to button type while thinking');
assert.match(copilotCode, /<Square\s+size=\{13\}\s+fill="currentColor"/, 'AICoPilot must render Square stop icon while thinking');
assert.match(copilotCode, /Stop execution/, 'AICoPilot stop button must include Stop execution title');
assert.doesNotMatch(copilotCode, /⏸ Pause/, 'AICoPilot must not render separate Pause button');
assert.doesNotMatch(copilotCode, /contextCatalog\.suggestions/, 'AICoPilot must not render contextCatalog.suggestions clutter chips');
assert.match(copilotCode, /evType\s*===\s*'run_paused'/, 'AICoPilot must handle run_paused stream event');
assert.match(copilotCode, /Paused at safe checkpoint/, 'AICoPilot must append Paused at safe checkpoint to timeline');
assert.match(copilotCode, /\/api\/runs\/\$\{encodeURIComponent\(msg\.runId\)\}\/retry-step/, 'AICoPilot must post step retries to /api/runs/{run_id}/retry-step');
assert.match(copilotCode, /↻ Retry/, 'AICoPilot must render Retry button for failed timeline steps');
assert.match(copilotCode, /✏ Edit & Retry/, 'AICoPilot must render Edit & Retry button for failed timeline steps');
assert.match(copilotCode, /DATASET_VERSION_MISMATCH/, 'AICoPilot must surface 409 DATASET_VERSION_MISMATCH conflicts');
const formattedTextCode = fs.readFileSync(
  path.join(rootDir, 'src', 'components', 'copilot', 'formattedText.jsx'),
  'utf8'
);
const renderFnMatch = formattedTextCode.match(/const\s+renderFormattedText\s*=\s*\(text\)\s*=>\s*\{[\s\S]*?return\s+parts\.map/);
assert.ok(renderFnMatch, 'formattedText renderer must define renderFormattedText');
assert.match(copilotCode, /createFormattedTextRenderer/, 'AICoPilot must wire the extracted formatted-text renderer');
assert.match(renderFnMatch[0], /!\\\[/, 'renderFormattedText must inspect markdown image tags');
assert.match(renderFnMatch[0], /https\?:\\\/\\\/\|data:image\\\/\|\\\//, 'renderFormattedText must allow only http://, https://, data:image/, or / image URLs');
assert.ok(
  renderFnMatch[0].indexOf('.replace(') < renderFnMatch[0].indexOf('.split('),
  'renderFormattedText must strip non-renderable markdown image tags before splitting bold/code tokens'
);
assert.doesNotMatch(copilotCode, /openThoughtDrawers|toggleThoughtDrawer|Thought process…/, 'AICoPilot must hide raw Chain-of-Thought drawer from normal chat messages');
assert.match(copilotCode, /currentLiveFocus/, 'AICoPilot must retain liveFocus status pill');
assert.match(copilotCode, /groupToolCallsByTurn/, 'AICoPilot must group toolCalls by turn/batch');
assert.match(copilotCode, /tools ran/, 'AICoPilot must render compact group header summary for multi-tool turns');
assert.match(copilotCode, /\/api\/chat\/file-preview\?path=/, 'AICoPilot must fetch inline file preview via GET /api/chat/file-preview');
assert.match(copilotCode, /Copy Path/, 'AICoPilot file preview modal must include secondary Copy Path button');
assert.match(copilotCode, /filePreview\.lines/, 'AICoPilot file preview modal must render line-numbered code/text view');
assert.match(copilotCode, /msg\.verificationWarning/, 'AICoPilot must surface verification_warning banner on messages');
assert.match(copilotCode, /slashPlanMatch/, 'AICoPilot must support /plan slash command submission');
assert.match(copilotCode, /\/api\/chat\/threads/, 'AICoPilot must persist and load saved chat threads via /api/chat/threads');
assert.match(copilotCode, /showThreadsPopover/, 'AICoPilot must manage lazy Threads switcher popover');
assert.match(copilotCode, /\+\s*New Chat/, 'AICoPilot Threads popover must expose + New Chat action');
assert.match(copilotCode, /onReplaceMessages/, 'AICoPilot must wire onReplaceMessages when loading or resetting threads');
assert.match(copilotCode, /\/api\/chat\/export-notebook/, 'AICoPilot must integrate POST /api/chat/export-notebook');
assert.match(copilotCode, /NO_EXPORTABLE_STEPS/, 'AICoPilot must surface NO_EXPORTABLE_STEPS export errors inline');
assert.match(copilotCode, /\/api\/ollama\/recommendations/, 'AICoPilot must fetch /api/ollama/recommendations in loadExtensionsData');
assert.match(copilotCode, /\/api\/ollama\/model\/pull/, 'AICoPilot must support pulling recommended Ollama models via /api/ollama/model/pull');
assert.match(copilotCode, /AIRGAP_BLOCKED/, 'AICoPilot must surface AIRGAP_BLOCKED guidance inline when Privacy Shield blocks model pulls');
console.log('✓ AICoPilot Plan/Act, clarification, Run Control & Feature 6 UI contract verified');

// 5. Inspect ReportingStudio.jsx
const reportingCode = readComponent('ReportingStudio.jsx');
assert.match(reportingCode, /export\s+default\s+function\s+ReportingStudio/, 'ReportingStudio must have a default export');
assert.match(reportingCode, /\/api\/reports\/evidence/, 'ReportingStudio must fetch /api/reports/evidence');
assert.match(reportingCode, /\/api\/reports\/generate/, 'ReportingStudio must post to /api/reports/generate');
assert.match(reportingCode, /\/api\/reports\/export/, 'ReportingStudio must fetch /api/reports/export');
assert.doesNotMatch(reportingCode, /window\.open\s*\(/, 'ReportingStudio must not use blocked window.open() in Electron');
assert.match(reportingCode, /createElement\(['"]iframe['"]\)/, 'ReportingStudio must print via Electron-safe hidden iframe');
assert.match(reportingCode, /Failed to load report evidence/, 'ReportingStudio must surface fetchEvidence HTTP errors');
assert.match(reportingCode, /setErrorMessage\(/, 'ReportingStudio must surface export/print errors inline');
assert.doesNotMatch(reportingCode, /\b(?:window\.)?alert\s*\(/, 'ReportingStudio must not call blocking alert() dialogs');
assert.match(reportingCode, /#090d16/, 'ReportingStudio must use dark workstation canvas token #090d16');
assert.match(reportingCode, /#0f172a/, 'ReportingStudio must use dark workstation card token #0f172a');
console.log('✓ ReportingStudio component contract verified');

// 6. Inspect Wave 1 Bug Fix Contracts
const sqlCode = readComponent('SqlStudio.jsx');
assert.doesNotMatch(sqlCode, /\/api\/intent\/plan/, 'SqlStudio must not call quarantined /api/intent/plan');
assert.match(sqlCode, /\/api\/sql\/relational-intent/, 'SqlStudio must call /api/sql/relational-intent');
assert.match(sqlCode, /\/api\/chat/, 'SqlStudio must route NL-to-SQL through /api/chat');
assert.match(sqlCode, /\/api\/sql\/nl-intent/, 'SqlStudio must support deterministic /api/sql/nl-intent compilation');
assert.doesNotMatch(sqlCode, /\b(?:window\.)?alert\s*\(/, 'SqlStudio must not call blocking alert() dialogs');

const dataPreviewCode = readComponent('DataPreview.jsx');
assert.match(dataPreviewCode, /actionError/, 'DataPreview must manage inline actionError state');
assert.doesNotMatch(dataPreviewCode, /\b(?:window\.)?alert\s*\(/, 'DataPreview must not call blocking alert() dialogs');

const dbModalCode = readComponent('DBConnectionModal.jsx');
assert.match(dbModalCode, /payload\.engine\s*===\s*'sqlite'\s*\|\|\s*payload\.db_type\s*===\s*'sqlite'/, 'DBConnectionModal must match sqlite engine or db_type');
assert.match(dbModalCode, /\/api\/datasets\/authorize-source/, 'DBConnectionModal must authorize source before connecting SQLite');
assert.match(dbModalCode, /source_authorization/, 'DBConnectionModal must pass source_authorization to /api/datasets/connect');

const codePanelCode = readComponent('CodePanel.jsx');
assert.match(codePanelCode, /autofixCode/, 'CodePanel must inspect autofix snippet fields');
assert.match(codePanelCode, /onSaveUserEdit\?\.\(autofixCode\)/, 'CodePanel Apply Autofix button must invoke onSaveUserEdit');

const opPanelCode = readComponent('OperationPanel.jsx');
assert.doesNotMatch(opPanelCode, /const\s+OPERATORS\s*=/, 'OperationPanel must remove dead unsupported filter OPERATORS');
assert.match(opPanelCode, /auditError/, 'OperationPanel must surface non-OK audit trail errors');
assert.match(opPanelCode, /columns_after\s*\|\|\s*preview\.columns_before\s*\|\|\s*preview\.columns/, 'OperationPanel must read top-level columns_after/columns_before');

const dsStudioCode = readComponent('DataScienceStudio.jsx');
assert.match(dsStudioCode, /\{elbowError\s*&&/, 'DataScienceStudio must visibly render elbowError');
assert.match(dsStudioCode, /setTestSplitRatio/, 'DataScienceStudio must wire test split selector');
assert.match(dsStudioCode, /setCvFolds/, 'DataScienceStudio must wire CV folds selector');
assert.match(dsStudioCode, /setDistBins/, 'DataScienceStudio must wire histogram bins selector');

const resultPanelCode = readComponent('ResultPanel.jsx');
assert.match(resultPanelCode, /resData\.name\s*\|\|\s*resData\.dataset\?\.name/, 'ResultPanel must handle top-level resData.name');
assert.match(resultPanelCode, /onDatasetPromoted/, 'ResultPanel must support onDatasetPromoted callback');
assert.match(resultPanelCode, /datapilot:dataset-created/, 'ResultPanel must dispatch datapilot:dataset-created event');
assert.doesNotMatch(resultPanelCode, /window\.prompt\s*\(/, 'ResultPanel must not call unsupported window.prompt() in Electron');
assert.doesNotMatch(resultPanelCode, /\b(?:window\.)?alert\s*\(/, 'ResultPanel must not call blocking alert() dialogs');
assert.match(resultPanelCode, /promotingDataset/, 'ResultPanel must manage promotingDataset inline prompt state');
assert.match(resultPanelCode, /Confirm Save/, 'ResultPanel must render Confirm Save button for dataset promotion');
assert.match(resultPanelCode, /Cancel/, 'ResultPanel must render Cancel button for dataset promotion');
assert.match(resultPanelCode, /saveError/, 'ResultPanel must render saveError inline in UI state');
console.log('✓ Wave 1 frontend component fixes verified');

// 7. Inspect App.jsx Shell Wiring
const appPath = path.join(rootDir, 'src', 'App.jsx');
assert.ok(fs.existsSync(appPath), 'App.jsx must exist');
const appCode = fs.readFileSync(appPath, 'utf8');

assert.doesNotMatch(appCode, /import\s+WorkflowsStudio/, 'App.jsx must not import removed WorkflowsStudio');
assert.doesNotMatch(appCode, /import\s+GovernancePanel/, 'App.jsx must not import removed GovernancePanel');
assert.doesNotMatch(appCode, /import\s+Header/, 'App.jsx must not import removed Header');
assert.doesNotMatch(appCode, /import\s+IntentPanel/, 'App.jsx must not import removed IntentPanel drawer');
assert.doesNotMatch(appCode, /import\s+InsightPanel/, 'App.jsx must not import removed InsightPanel drawer');
assert.doesNotMatch(appCode, /isRightPanelCollapsed/, 'App.jsx must not track removed isRightPanelCollapsed state');
assert.doesNotMatch(appCode, /Intent & Evidence Insights/, 'App.jsx must not render removed Intent & Evidence Insights drawer');
assert.match(appCode, /import\s+TitleBar\s+from\s+'\.\/components\/TitleBar'/, 'App.jsx must import TitleBar');
assert.match(appCode, /import\s+Ribbon\s+from\s+'\.\/components\/Ribbon'/, 'App.jsx must import Ribbon');
assert.match(appCode, /import\s+ReceiptsModal\s+from\s+'\.\/components\/ReceiptsModal'/, 'App.jsx must import ReceiptsModal');
assert.match(appCode, /import\s+AICoPilot\s+from\s+'\.\/components\/AICoPilot'/, 'App.jsx must import AICoPilot');
assert.match(appCode, /import\s+ReportingStudio\s+from\s+'\.\/components\/ReportingStudio'/, 'App.jsx must import ReportingStudio');
assert.doesNotMatch(appCode, /import\s+StatusBar\s+from\s+'\.\/components\/StatusBar'/, 'App.jsx must not import the removed Home footer StatusBar');
assert.doesNotMatch(appCode, /<StatusBar\b/, 'App.jsx must not render the removed Home footer StatusBar');
assert.match(appCode, /<Ribbon[\s\S]*onOpenReceiptModal=/, 'App.jsx must wire onOpenReceiptModal into Ribbon');
assert.match(appCode, /<ReceiptsModal[^>]*isOpen=\{isReceiptModalOpen\}/, 'App.jsx must render ReceiptsModal controlled by isReceiptModalOpen');
assert.match(appCode, /<ReportingStudio\s+activeDataset=\{activeDataset\}/, 'App.jsx must render ReportingStudio');
assert.doesNotMatch(appCode, /window\.prompt\s*\(/, 'App.jsx must not call unsupported window.prompt() in Electron');
assert.doesNotMatch(appCode, /\b(?:window\.)?alert\s*\(/, 'App.jsx must not call blocking alert() dialogs');
assert.match(appCode, /appNotice/, 'App.jsx must manage dismissible appNotice toast state');
assert.match(appCode, /folderPathPromptOpen/, 'App.jsx must manage folderPathPromptOpen inline modal state');
assert.match(appCode, /manualFolderPath/, 'App.jsx must track manualFolderPath input state');
assert.match(appCode, /handleReplaceMessages/, 'App.jsx must define handleReplaceMessages callback');
assert.match(appCode, /type:\s*['"]SET_MESSAGES['"]/, 'App.jsx handleReplaceMessages must dispatch SET_MESSAGES');
assert.match(appCode, /onReplaceMessages=\{handleReplaceMessages\}/, 'App.jsx must pass onReplaceMessages to AICoPilot');
assert.doesNotMatch(appCode, /onChangeCopilotWidth=/, 'App.jsx must not pass unused onChangeCopilotWidth prop to AICoPilot');
console.log('✓ App.jsx Phase 20–24 shell wiring verified');

// 8. Verify no file under src/ calls blocking browser dialogs (window.prompt, alert, confirm)
const walkSrcFiles = (dir) => {
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  return entries.flatMap((entry) => {
    const fullPath = path.join(dir, entry.name);
    return entry.isDirectory() ? walkSrcFiles(fullPath) : [fullPath];
  });
};
for (const srcFile of walkSrcFiles(path.join(rootDir, 'src'))) {
  const relPath = path.relative(rootDir, srcFile);
  const srcText = fs.readFileSync(srcFile, 'utf8');
  assert.doesNotMatch(
    srcText,
    /\bwindow\.prompt\s*\(/,
    `${relPath} must not call window.prompt()`
  );
  assert.doesNotMatch(
    srcText,
    /\b(?:window\.)?alert\s*\(/,
    `${relPath} must not call blocking alert() or window.alert()`
  );
  assert.doesNotMatch(
    srcText,
    /\b(?:window\.)?confirm\s*\(/,
    `${relPath} must not call blocking confirm() or window.confirm()`
  );
}
console.log('✓ Zero window.prompt(), alert(), window.alert(), confirm(), or window.confirm() calls verified across src/');

console.log('--- All UI Component Contract Tests Passed! ---');
