import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const copilot = fs.readFileSync(path.join(root, 'src', 'components', 'AICoPilot.jsx'), 'utf8');

function extractBalancedDiv(source, divOpenIndex) {
  const tagRegex = /<div(?=\s|>|\/)|<\/div\s*>/g;
  tagRegex.lastIndex = divOpenIndex;
  let depth = 0;
  let match;

  while ((match = tagRegex.exec(source)) !== null) {
    if (match[0].startsWith('</')) {
      depth -= 1;
      if (depth === 0) {
        return source.slice(divOpenIndex, tagRegex.lastIndex);
      }
      continue;
    }

    // Scan opening <div ...> tag past braces/attribute quotes so `=>` in handlers cannot prematurely end the tag.
    let i = tagRegex.lastIndex;
    let braceDepth = 0;
    let quote = null;
    while (i < source.length) {
      const ch = source[i];
      if (quote) {
        if (ch === '\\') {
          i += 2;
          continue;
        }
        if (ch === quote) quote = null;
      } else if (ch === '"' || ch === "'" || ch === '`') {
        quote = ch;
      } else if (ch === '{') {
        braceDepth += 1;
      } else if (ch === '}') {
        if (braceDepth > 0) braceDepth -= 1;
      } else if (ch === '>' && braceDepth === 0) {
        const selfClosing = source[i - 1] === '/';
        if (!selfClosing) depth += 1;
        tagRegex.lastIndex = i + 1;
        if (depth === 0) {
          return source.slice(divOpenIndex, i + 1);
        }
        break;
      }
      i += 1;
    }
    if (i >= source.length) break;
  }

  assert.fail('Toolbar <div> inside copilot-composer must be structurally balanced');
}

function assertEscapeCloses(source, setterCall, label, stateVar) {
  const escapeRegex = /key\s*[!=]==\s*['"]Escape['"]/g;
  let match;
  let found = false;

  while ((match = escapeRegex.exec(source)) !== null) {
    const windowSlice = source.slice(match.index, match.index + 500);
    const setterIdx = windowSlice.indexOf(setterCall);
    if (setterIdx === -1) continue;

    const between = windowSlice.slice(0, setterIdx);
    if (/\b(?:onClick|onPointerDown|useEffect\s*\(|addEventListener\(\s*['"]pointerdown['"])/.test(between)) {
      continue;
    }

    // If inside an early-return useEffect guard, verify the guard includes stateVar so Escape still fires when only that popover is open.
    const beforeSlice = source.slice(Math.max(0, match.index - 320), match.index);
    const lastEffectIdx = beforeSlice.lastIndexOf('useEffect(');
    if (lastEffectIdx !== -1) {
      const effectHead = beforeSlice.slice(lastEffectIdx);
      const guardMatch = effectHead.match(/if\s*\(([^)]+)\)\s*return\b/);
      if (guardMatch && !new RegExp(`\\b${stateVar}\\b`).test(guardMatch[1])) {
        continue;
      }
    }

    found = true;
    break;
  }

  assert.ok(found, `Escape key handling must close ${label} (${setterCall})`);
}

const formAttrMatch = copilot.match(/data-testid=["']copilot-composer["']/);
assert.ok(formAttrMatch, 'Composer needs a stable root for narrow-width layout verification');
const formStart = formAttrMatch.index;
const formOpen = copilot.lastIndexOf('<form', formStart);
const formEnd = copilot.indexOf('</form>', formStart);
assert.ok(formOpen >= 0 && formEnd > formStart, 'Composer form must be structurally complete');
const composer = copilot.slice(formOpen, formEnd + '</form>'.length);

assert.equal(
  (composer.match(/<textarea\b/g) || []).length,
  1,
  'Composer must contain exactly 1 <textarea> (no duplicate squeezed textarea inside toolbar)'
);

const inputAttrMatch = composer.match(/data-testid=["']copilot-composer-input["']/);
const toolbarAttrMatch = composer.match(/data-testid=["']copilot-composer-toolbar["']/);
assert.ok(inputAttrMatch, 'Composer must expose its full-width prompt row');
assert.ok(toolbarAttrMatch, 'Composer must expose its controls toolbar row');
const inputIndex = inputAttrMatch.index;
const toolbarIndex = toolbarAttrMatch.index;
assert.ok(toolbarIndex > inputIndex, 'Prompt row must render before the controls toolbar');

const inputOpen = composer.lastIndexOf('<textarea', inputIndex);
assert.ok(
  inputOpen >= 0 && !/<\/textarea>|<[a-z]/i.test(composer.slice(inputOpen + '<textarea'.length, inputIndex)),
  'data-testid="copilot-composer-input" must live directly on the <textarea> element'
);
const selfCloseIdx = composer.indexOf('/>', inputIndex);
const tagCloseIdx = composer.indexOf('</textarea>', inputIndex);
const inputEnd =
  selfCloseIdx !== -1 && (tagCloseIdx === -1 || selfCloseIdx < tagCloseIdx)
    ? selfCloseIdx + 2
    : tagCloseIdx !== -1
      ? tagCloseIdx + '</textarea>'.length
      : -1;
assert.ok(inputEnd > inputIndex, 'Prompt <textarea> must be properly closed');
const input = composer.slice(inputOpen, inputEnd);

const composerHeader = composer.slice(0, inputOpen);
assert.match(
  composerHeader,
  /display:\s*['"]flex['"]/,
  'Composer form must use flex layout for its two vertical regions'
);
assert.match(
  composerHeader,
  /flexDirection:\s*['"]column['"]/,
  'Composer must stack the prompt above its controls instead of squeezing everything into one row'
);

assert.match(input, /width:\s*['"]100%['"]/, 'Prompt must retain the full available width');
assert.match(input, /minWidth:\s*0/, 'Prompt needs a zero min-width guard inside the resizable panel');
assert.match(input, /boxSizing:\s*['"]border-box['"]/, 'Prompt must use border-box sizing so padding cannot overflow narrow panels');
assert.match(input, /maxHeight:\s*160/, 'Prompt must keep its existing bounded growth');

const toolbarOpen = composer.lastIndexOf('<div', toolbarIndex);
assert.ok(toolbarOpen > inputEnd, 'Full-width <textarea> must close before the controls toolbar opens');
const toolbar = extractBalancedDiv(composer, toolbarOpen);

assert.doesNotMatch(
  toolbar,
  /<textarea\b/,
  'Toolbar must contain 0 <textarea> elements (catches squeezed duplicate textarea between Plan/Act and Send)'
);

const firstChildPos = toolbar.slice(1).search(/<(?:button|div)\b/);
const toolbarHeader = firstChildPos === -1 ? toolbar : toolbar.slice(0, firstChildPos + 1);
assert.match(toolbarHeader, /display:\s*['"]flex['"]/, 'Toolbar must use a flex row container');
assert.match(toolbarHeader, /flexWrap:\s*['"]wrap['"]/, 'Toolbar must wrap cleanly at the 320px panel minimum');
assert.match(toolbarHeader, /minWidth:\s*0/, 'Toolbar needs a narrow-panel shrink guard');
assert.doesNotMatch(toolbar, /writingMode/, 'Composer controls must never fall back to vertical text');

const attachPos = toolbar.indexOf('▣ Attach screen');
const accessPos = toolbar.search(/aria-label=["']Access level["']/);
const modePos = toolbar.search(/aria-label=["']Copilot mode["']/);
const sendPos = toolbar.search(/title=\{isThinking\s*\?\s*['"]Stop execution['"]\s*:\s*['"]Send query['"]\}/);

assert.ok(attachPos >= 0, 'Attach screen must remain in the toolbar');
assert.ok(accessPos >= 0, 'Access selector must remain in the toolbar');
assert.ok(modePos >= 0, 'Plan/Act selector must remain in the toolbar');
assert.ok(sendPos >= 0, 'Send/stop control must remain in the toolbar');
assert.ok(
  attachPos < sendPos && accessPos < sendPos && modePos < sendPos,
  'Left control group (Attach screen, Access level, Copilot mode) must precede Send/Stop'
);

const sendButtonOpen = toolbar.lastIndexOf('<button', sendPos);
assert.ok(sendButtonOpen >= 0, 'Send/stop control must be a <button> inside the toolbar');
const sendButtonClose = toolbar.indexOf('</button>', sendPos);
const sendRegion = toolbar.slice(
  Math.max(modePos, sendButtonOpen - 120),
  sendButtonClose !== -1 ? sendButtonClose : sendPos + 120
);
const hasSendMarginAuto = /marginLeft:\s*['"]auto['"]/.test(sendRegion);
const hasToolbarSpaceBetween = /justifyContent:\s*['"]space-between['"]/.test(toolbarHeader);
const toolbarBodyAfterHeader = toolbar.slice(toolbarHeader.length).trimStart().replace(/^\{\/\*[\s\S]*?\*\/\}\s*/, '');
const hasGroupedLeftControls = toolbarBodyAfterHeader.startsWith('<div');

assert.ok(
  hasSendMarginAuto || (hasToolbarSpaceBetween && hasGroupedLeftControls),
  'Send/stop button must be right-aligned via marginLeft: "auto" or toolbar justifyContent: "space-between" with a left control group'
);

assert.match(input, /placeholder=["']Ask anything\.\.\.["']/, 'Prompt placeholder must remain');
assert.match(input, /e\.key\s*===\s*['"]Enter['"]\s*&&\s*!e\.shiftKey/, 'Enter must still submit while Shift+Enter remains available');
assert.match(input, /!e\.nativeEvent\?\.isComposing/, 'IME composition must not accidentally submit');
assert.match(input, /handleSendQuery\(e\)/, 'Keyboard submission must keep the existing send path');

assertEscapeCloses(input, 'setAtMention(null)', '@mention context picker', 'atMention');
assertEscapeCloses(copilot, 'setShowAccessMenu(false)', 'Access level menu', 'showAccessMenu');
assertEscapeCloses(copilot, 'setShowModeDropdown(false)', 'Copilot mode dropdown', 'showModeDropdown');

assert.doesNotMatch(copilot, />\s*Quick:\s*</i, 'The visible QUICK label must be removed');
assert.doesNotMatch(copilot, /quickPills\.map\s*\(/, 'The visible quick-action pill strip must be removed');

console.log('✓ Clean responsive Copilot composer contract verified');
