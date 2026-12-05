import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = (relative) => fs.readFileSync(path.join(ROOT, relative), 'utf8');

test('Phase 29 renderer sources are trackable despite the generated output ignore rule', () => {
  for (const relative of [
    'src/components/output/EChartsCanvas.jsx',
    'src/components/output/SandboxedHtmlWidget.jsx',
    'src/components/output/UniversalBlockRenderers.jsx',
  ]) {
    assert.throws(
      () => execFileSync('git', ['check-ignore', '-q', relative], { cwd: ROOT }),
      (error) => error?.status === 1,
      `${relative} must not be ignored by git`,
    );
  }
});

test('artifact downloads cannot send the local bearer token to an external URL', () => {
  const source = read('src/components/output/UniversalBlockRenderers.jsx');
  assert.match(source, /target\.origin !== allowedBase\.origin/);
  assert.match(source, /target\.pathname !== ['"]\/api\/chat\/download-artifact-file['"]/);
  assert.match(source, /credentials:\s*['"]omit['"]/);
  assert.match(source, /redirect:\s*['"]error['"]/);
  assert.match(source, /Blocked unsafe artifact download URL/);
  assert.doesNotMatch(source, /if \(\/\^https\?:\\\/\\\//);
});

test('sandbox closes non-fetch exfiltration channels and rejects privileged file links', () => {
  const source = read('src/components/output/SandboxedHtmlWidget.jsx');
  for (const directive of [
    "connect-src 'none'",
    "object-src 'none'",
    "frame-src 'none'",
    "worker-src 'none'",
    "media-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
    "navigate-to 'none'",
  ]) {
    assert.ok(source.includes(directive), `missing CSP directive: ${directive}`);
  }
  assert.match(source, /sandbox="allow-scripts"/);
  assert.doesNotMatch(source, /allow-same-origin|allow-top-navigation|allow-popups/);
  assert.doesNotMatch(source, /parsed\.protocol === ['"]file:/);
});

test('structured renderers stay ahead of the HTML escape hatch and cover markdown', () => {
  const source = read('src/components/output/UniversalBlockRenderers.jsx');
  const priority = (kind) => Number(source.match(new RegExp(`\\b${kind}:\\s*(\\d+)`))?.[1]);
  assert.ok(priority('echarts') > priority('html_sandbox'));
  assert.ok(priority('grid') > priority('html_sandbox'));
  assert.match(source, /mime === ['"]text\/markdown['"]/);
  assert.match(source, /data-testid="markdown-block-renderer"/);
  assert.match(source, /visibleLineLimit = compact \? 400 : 2000/);
  assert.match(source, /maxColumns = 100/);
});

test('malformed ECharts options fail visibly and chart lifecycle remains bounded', () => {
  const source = read('src/components/output/EChartsCanvas.jsx');
  assert.match(source, /chart\.setOption\(resolvedOption/);
  assert.match(source, /catch \(err\)/);
  assert.match(source, /data-testid="echarts-canvas-error"/);
  assert.match(source, /role="alert"/);
  assert.match(source, /chart\.dispose\(\)/);
  assert.match(source, /ro\.disconnect\(\)/);
  assert.match(source, /removeEventListener\(['"]resize['"]/);
  assert.match(source, /aria-label=\{displayTitle\}/);
});
