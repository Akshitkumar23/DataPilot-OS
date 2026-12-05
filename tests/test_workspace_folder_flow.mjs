import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const app = readFileSync(new URL('../src/App.jsx', import.meta.url), 'utf8');
const copilot = readFileSync(new URL('../src/components/AICoPilot.jsx', import.meta.url), 'utf8');
const streamClient = readFileSync(new URL('../src/utils/runStreamClient.js', import.meta.url), 'utf8');

test('folder selection separates workspace authorization from reconciliation', () => {
  assert.match(app, /Use as workspace/);
  assert.match(app, /Reconcile data files/);
  assert.match(app, /api\/agent\/workspaces\/authorize/);
  assert.doesNotMatch(app.slice(app.indexOf('const handleOpenFolderPrompt'), app.indexOf('const handleConfirmManualFolder')), /handleConnect\(dirPath\)/);
});

test('Copilot exposes browse, durable resume and journal-backed per-run undo', () => {
  assert.match(copilot, /Browse…/);
  assert.match(copilot, /Resume safely/);
  assert.match(copilot, /Undo reversible changes/);
  assert.match(copilot, /lastTerminalRunId/);
  assert.match(streamClient, /path = '\/api\/chat\/stream'/);
  assert.match(streamClient, /resume_checkpoint/);
  assert.match(streamClient, /undo_available/);
});

test('screen attachment is exact-target and honestly local-only without multimodal support', () => {
  assert.match(copilot, /captureTargetWindow/);
  assert.match(copilot, /Choose one exact window to capture locally/);
  assert.match(copilot, /current model cannot inspect this image/);
  assert.doesNotMatch(copilot, /Scanned Active Window:/);
});
