import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const main = readFileSync(new URL('../electron/main.cjs', import.meta.url), 'utf8');
const preload = readFileSync(new URL('../electron/preload.cjs', import.meta.url), 'utf8');
const actions = readFileSync(new URL('../src/components/output/NativeArtifactActions.jsx', import.meta.url), 'utf8');
const renderers = readFileSync(new URL('../src/components/output/UniversalBlockRenderers.jsx', import.meta.url), 'utf8');

function handlerSlice(channel, width = 5000) {
  const marker = `ipcMain.handle('${channel}'`;
  const start = main.indexOf(marker);
  assert.ok(start >= 0, `missing IPC handler ${channel}`);
  return main.slice(start, start + width);
}

test('preload exposes only three narrow opaque-grant artifact actions', () => {
  for (const method of ['openArtifact', 'revealArtifact', 'saveArtifactCopy']) {
    assert.match(preload, new RegExp(`${method}:\\s*\\([^)]*grant`));
  }
  assert.doesNotMatch(preload, /ipcRenderer\.(?:send|invoke)\s*[,}]/);
  assert.doesNotMatch(actions, /window\.electronAPI\.[A-Za-z]+\([^)]*(?:path|contentUri|downloadUrl)/i);
  assert.match(actions, /grant/i);
});

test('all native artifact IPC handlers validate the trusted main-frame sender', () => {
  for (const channel of ['artifact:open', 'artifact:reveal', 'artifact:saveCopy']) {
    const source = handlerSlice(channel);
    assert.match(source, /assertTrustedIpcSender\(event\)/);
    assert.match(source, /grant/i);
    assert.match(source, /consume/i);
    assert.match(source, /127\.0\.0\.1|localhost/);
    assert.doesNotMatch(source, /shell\.openExternal/);
  }
});

test('main process rejects remote redirects, traversal, devices, UNC, symlink escape, and directories', () => {
  assert.match(main, /redirect:\s*['"]error['"]|redirect.*manual/i);
  assert.match(main, /https?:.*(?:reject|blocked)|loopback|127\.0\.0\.1/i);
  assert.match(main, /realpath|lstat|symlink/i);
  assert.match(main, /UNC|network share|isUnc|^\\\\/im);
  assert.match(main, /device path|\\\\\.\\|\\\\\?\\/i);
  assert.match(main, /isFile\(\)|not a file|regular file/i);
  assert.match(main, /path traversal|outside.*root|containment|relative\(/i);
});

test('Save Copy is disk-streamed, partial, fsynced, atomically renamed, and cleaned on failure', () => {
  const source = handlerSlice('artifact:saveCopy', 9000);
  assert.match(source, /\.partial/);
  assert.match(source, /createReadStream|pipeline\(|copyFile/);
  assert.match(source, /createWriteStream|copyFile/);
  assert.match(source, /fsync|datasync|sync\(\)/i);
  assert.match(source, /rename/);
  assert.match(source, /unlink|rm\(/);
  assert.match(source, /showSaveDialog/);
  assert.doesNotMatch(source, /readFileSync|readFile\(/);
});

test('renderer never uses Blob for files above 100 MiB and keeps a bounded browser fallback', () => {
  const combined = `${actions}\n${renderers}`;
  assert.match(combined, /100\s*\*\s*1024\s*\*\s*1024|100_MIB|MAX_BROWSER_DOWNLOAD/i);
  assert.match(combined, /size_bytes|sizeBytes/);
  assert.match(combined, /saveArtifactCopy|native/i);
  const blobIndex = combined.indexOf('.blob()');
  if (blobIndex >= 0) {
    const nearby = combined.slice(Math.max(0, blobIndex - 1800), blobIndex + 400);
    assert.match(nearby, /100\s*\*\s*1024\s*\*\s*1024|MAX_BROWSER_DOWNLOAD|size_bytes|sizeBytes/i);
  }
});

test('opaque grant actions do not leak an absolute source path into renderer state or markup', () => {
  assert.doesNotMatch(actions, /data-(?:path|source-path)=/i);
  assert.doesNotMatch(actions, /title=\{[^}]*(?:content_uri|contentUri|sourcePath|\.path)/i);
  assert.doesNotMatch(actions, /console\.(?:log|debug)\([^)]*(?:path|grant)/i);
  assert.match(actions, /filename/i);
});

