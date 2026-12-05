import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const main = readFileSync(new URL('../electron/main.cjs', import.meta.url), 'utf8');
const preload = readFileSync(new URL('../electron/preload.cjs', import.meta.url), 'utf8');

test('privileged capture validates sender and consumes an exact backend grant', () => {
  assert.match(main, /function assertTrustedIpcSender\(event\)/);
  assert.match(main, /event\.senderFrame !== event\.sender\.mainFrame/);
  assert.match(main, /ipcMain\.handle\('screen:captureTarget'/);
  assert.match(main, /assertTrustedIpcSender\(event\)/);
  assert.match(main, /capture-grant\/consume/);
  assert.match(main, /current\.window\.pid !== expected\.pid/);
  assert.match(main, /process_started_at !== expected\.process_started_at/);
  assert.match(main, /types: \['window'\]/);
  assert.doesNotMatch(main, /types: options\.types \|\| \['screen'\]/);
  assert.match(preload, /captureTargetWindow: \(grant\)/);
});

test('native file and directory pickers validate their IPC sender', () => {
  for (const channel of ['dialog:openFile', 'dialog:openDirectory']) {
    const start = main.indexOf(`ipcMain.handle('${channel}'`);
    assert.ok(start >= 0);
    assert.match(main.slice(start, start + 180), /assertTrustedIpcSender\(event\)/);
  }
});

test('packaged privileged IPC is pinned to the exact renderer entry file', () => {
  assert.match(main, /function isTrustedRendererUrl\(rawUrl\)/);
  assert.match(main, /fileURLToPath\(parsed\)/);
  assert.match(main, /dist', 'index\.html'/);
  assert.doesNotMatch(main, /trustedPackaged\s*=\s*app\.isPackaged\s*&&\s*senderUrl\.protocol\s*===\s*'file:'/);
});

test('sandboxed widget frames cannot navigate or create a network side channel', () => {
  assert.match(main, /function isAllowedSubframeNavigation\(rawUrl\)/);
  assert.match(main, /rawUrl === 'about:blank' \|\| rawUrl === 'about:srcdoc'/);
  assert.match(main, /webContents\.on\('will-frame-navigate', \(event\) =>/);
  assert.match(main, /!event\.isMainFrame && !isAllowedSubframeNavigation\(event\.url\)/);
  assert.match(main, /webRequest\.onBeforeRequest/);
  assert.match(main, /resourceType === 'subFrame'/);
  assert.match(main, /frame !== frame\.top/);
  assert.match(main, /frame \? frame !== frame\.top : resourceType !== 'mainFrame'/);
  assert.match(main, /protocol === 'data:' \|\| protocol === 'blob:'/);
  assert.match(main, /resourceType === 'image' \|\| resourceType === 'font'/);
});

test('window and top-frame navigation only open safe external protocols from the trusted renderer', () => {
  assert.match(main, /function isSafeExternalUrl\(rawUrl\)/);
  assert.match(main, /protocol === 'http:' \|\| protocol === 'https:' \|\| protocol === 'mailto:'/);
  assert.match(main, /setWindowOpenHandler\(\(\{ url, referrer \}\)/);
  assert.match(main, /isSafeExternalUrl\(url\) && isTrustedRendererUrl\(referrerUrl\)/);
  assert.match(main, /webContents\.on\('will-navigate', \(event\) =>/);
  assert.match(main, /if \(isSafeExternalUrl\(event\.url\)\)/);
  assert.doesNotMatch(main, /shell\.openExternal\(url\);/);
});
