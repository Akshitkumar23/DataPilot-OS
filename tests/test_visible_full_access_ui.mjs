import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const copilot = fs.readFileSync(path.join(root, 'src', 'components', 'AICoPilot.jsx'), 'utf8');
const app = fs.readFileSync(path.join(root, 'src', 'App.jsx'), 'utf8');

const accessControlCount = (copilot.match(/aria-label=["']Access level["']/g) || []).length;
assert.equal(accessControlCount, 1, 'Copilot must render exactly one visible access selector');
assert.match(copilot, /aria-expanded=/, 'Access selector must expose its open state to assistive technology');
assert.match(copilot, /▣ Attach screen/, 'Attach screen must remain beside the composer controls');

for (const level of ['review', 'auto_edit', 'full_access']) {
  assert.match(copilot, new RegExp(`data-access-level=["']${level}["']`), `Missing ${level} access choice`);
}
assert.equal((copilot.match(/data-access-level=["']full_access["']/g) || []).length, 1, 'Full access choice must not be duplicated');

assert.match(
  copilot,
  /handleUpdateAgentPolicy\(\{\s*policy:\s*['"]review['"],\s*full_access:\s*false\s*\}\)/,
  'Ask for approval must keep filesystem access scoped'
);
assert.match(
  copilot,
  /handleUpdateAgentPolicy\(\{\s*policy:\s*['"]auto_edit['"],\s*full_access:\s*false\s*\}\)/,
  'Approve for me must keep filesystem access scoped'
);
assert.match(
  copilot,
  /handleUpdateAgentPolicy\(\{\s*policy:\s*['"]autonomous['"],\s*full_access:\s*true\s*\}\)/,
  'Only Full access may enable expanded filesystem access'
);

assert.match(copilot, /full_access:\s*false/, 'Missing policy data must fall back to disabled full access');
assert.doesNotMatch(copilot, /⚡ Skills & MCP/, 'Removed Skills & MCP control must not be visible');
assert.doesNotMatch(copilot, /aria-label=["']Skills & MCP Extensions["']/, 'Removed Skills & MCP control must not remain accessible');

assert.doesNotMatch(app, /import\s+StatusBar\b/, 'Home must not import the removed status footer');
assert.doesNotMatch(app, /<StatusBar\b/, 'Home must not render the removed status footer');
for (const removedLabel of ['DataPilot OS Ready', '100% Air-Gapped', 'RAM:', 'Disk Spilling']) {
  assert.ok(!app.includes(removedLabel), `Home must not contain removed footer label: ${removedLabel}`);
}

console.log('✓ Visible Full access selector and clean Home footer contract verified');
