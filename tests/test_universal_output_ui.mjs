import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import { register } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');

// Register an in-memory JSX loader powered by Vite's OXC compiler (no dev server or file watchers).
// Also supports `?hooktest=1` to execute real component hook & event handlers deterministically in Node.
const viteUrl = import.meta.resolve('vite');
const jsxLoaderCode = `
import fs from 'node:fs';
import { transformWithOxc } from ${JSON.stringify(viteUrl)};

export async function resolve(specifier, context, nextResolve) {
  if (specifier === 'datapilot-hook-shim' || specifier === 'datapilot-jsx-shim') {
    return { url: 'virtual:' + specifier, shortCircuit: true };
  }
  const [cleanSpec, query] = specifier.split('?');
  const suffix = query ? '?' + query : '';
  if ((cleanSpec.startsWith('./') || cleanSpec.startsWith('../')) && !/\\.\\w+$/.test(cleanSpec)) {
    for (const ext of ['.jsx', '.js']) {
      const candidate = new URL(cleanSpec + ext, context.parentURL);
      if (fs.existsSync(candidate)) {
        return nextResolve(candidate.href + suffix, context);
      }
    }
  }
  return nextResolve(specifier, context);
}

export async function load(url, context, nextLoad) {
  if (url === 'virtual:datapilot-hook-shim') {
    return {
      format: 'module',
      shortCircuit: true,
      source: \`
        const h = () => globalThis.__DP_HOOK_HARNESS__;
        const ReactStub = {
          useState: (init) => h().useState(init),
          useRef: (init) => h().useRef(init),
          useMemo: (fn) => fn(),
          useCallback: (fn) => fn,
          useEffect: (fn) => h().useEffect(fn),
        };
        export default ReactStub;
        export const useState = ReactStub.useState;
        export const useRef = ReactStub.useRef;
        export const useMemo = ReactStub.useMemo;
        export const useCallback = ReactStub.useCallback;
        export const useEffect = ReactStub.useEffect;
      \`,
    };
  }
  if (url === 'virtual:datapilot-jsx-shim') {
    return {
      format: 'module',
      shortCircuit: true,
      source: \`
        export function jsx(type, props, key) { return { type, props: props || {}, key }; }
        export const jsxs = jsx;
        export const Fragment = Symbol.for('react.fragment');
      \`,
    };
  }
  const [cleanUrl, query] = url.split('?');
  if (cleanUrl.endsWith('.jsx')) {
    const source = fs.readFileSync(new URL(cleanUrl), 'utf8');
    const out = await transformWithOxc(source, cleanUrl, {
      lang: 'jsx',
      jsx: { runtime: 'automatic' },
    });
    let code = out.code;
    if (query && query.includes('hooktest=1')) {
      code = code
        .replace(/from\\s*['"]react['"]/g, 'from "datapilot-hook-shim"')
        .replace(/from\\s*['"]react\\/jsx-runtime['"]/g, 'from "datapilot-jsx-shim"');
    }
    return { format: 'module', shortCircuit: true, source: code };
  }
  return nextLoad(url, context);
}
`;
register(`data:text/javascript;base64,${Buffer.from(jsxLoaderCode).toString('base64')}`, import.meta.url);

const { default: SandboxedHtmlWidget, SANDBOX_CSP, wrapSandboxedHtml } = await import(
  '../src/components/output/SandboxedHtmlWidget.jsx'
);
const { default: EChartsCanvas, plotlySpecToEChartsOption } = await import(
  '../src/components/output/EChartsCanvas.jsx'
);
const { default: InteractiveChart } = await import('../src/components/InteractiveChart.jsx');
const {
  DisplayBundleRenderer,
  DiffBlockRenderer,
  FileDownloadCardRenderer,
  DocumentPreviewRenderer,
  WebCitationRenderer,
  MetricsMatrixRenderer,
  JsonTreeRenderer,
} = await import('../src/components/output/UniversalBlockRenderers.jsx');
const { createFormattedTextRenderer } = await import('../src/components/copilot/formattedText.jsx');
const { artifactDocToPresentation } = await import('../src/utils/runStreamClient.js');
const { initialWorkflowState, workflowReducer } = await import('../src/state/workflowStore.js');
const { default: ResultPanel } = await import('../src/components/ResultPanel.jsx');

function createHookHarness() {
  const states = [];
  const refs = [];
  const effects = [];
  let stateIdx = 0;
  let refIdx = 0;

  return {
    states,
    refs,
    effects,
    beginRender() {
      stateIdx = 0;
      refIdx = 0;
      effects.length = 0;
    },
    useState(init) {
      const idx = stateIdx++;
      if (!(idx in states)) {
        states[idx] = typeof init === 'function' ? init() : init;
      }
      const setState = (updater) => {
        states[idx] = typeof updater === 'function' ? updater(states[idx]) : updater;
      };
      return [states[idx], setState];
    },
    useRef(init) {
      const idx = refIdx++;
      if (!(idx in refs)) {
        refs[idx] = { current: init };
      }
      return refs[idx];
    },
    useEffect(fn) {
      effects.push(fn);
    },
  };
}

function findElements(node, predicate, out = []) {
  if (!node || typeof node !== 'object') return out;
  if (Array.isArray(node)) {
    for (const item of node) findElements(item, predicate, out);
    return out;
  }
  if (predicate(node)) out.push(node);
  if (node.props?.children !== undefined) {
    findElements(node.props.children, predicate, out);
  }
  return out;
}

// ---------------------------------------------------------------------------
// 1. SandboxedHtmlWidget Security, Isolation & JSON-RPC Bridge
// ---------------------------------------------------------------------------

test('SandboxedHtmlWidget: wrapSandboxedHtml enforces strict CSP first in <head> and resists CSP escape', () => {
  const expectedCsp =
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'; object-src 'none'; frame-src 'none'; worker-src 'none'; media-src 'none'; base-uri 'none'; form-action 'none'; navigate-to 'none';";
  assert.equal(SANDBOX_CSP, expectedCsp);

  const hostileHtml = [
    '<!DOCTYPE html>',
    '<html>',
    '<head>',
    '<meta HTTP-EQUIV=Content-Security-Policy content="default-src *; connect-src *">',
    "<meta http-equiv='content-security-policy' content=\"script-src 'unsafe-eval'\">",
    '<title>Adversarial</title>',
    '</head>',
    '<body><div id="app">Hello</div><script>fetch("https://evil.invalid")</script></body>',
    '</html>',
  ].join('\n');

  const wrapped = wrapSandboxedHtml(hostileHtml);
  const headIdx = wrapped.indexOf('<head>');
  const cspTag = `<meta http-equiv="Content-Security-Policy" content="${expectedCsp}">`;
  const cspIdx = wrapped.indexOf(cspTag);
  const charsetIdx = wrapped.indexOf('<meta charset="utf-8">');

  assert.ok(headIdx >= 0 && cspIdx > headIdx, 'CSP meta tag must appear inside <head>');
  assert.ok(cspIdx < charsetIdx, 'Strict sandbox CSP must be the very first child of <head>');
  assert.equal(
    (wrapped.match(/http-equiv\s*=\s*["']?content-security-policy["']?/gi) || []).length,
    1,
    'Prior adversarial CSP meta tags must be stripped so only strict CSP remains'
  );
  assert.match(wrapped, /background:\s*#090d16/, 'Dark workstation defaults must be injected');
  assert.match(wrapped, /ui\/notifications\/size-changed/, 'ResizeObserver bridge must be injected');
  assert.equal(wrapSandboxedHtml('   '), '');
  assert.equal(wrapSandboxedHtml(null), '');
});

test('SandboxedHtmlWidget: SSR iframe sandbox strictly omits allow-same-origin, allow-top-navigation, allow-popups', () => {
  const html = renderToStaticMarkup(
    React.createElement(SandboxedHtmlWidget, {
      html: '<p>Interactive KPI</p>',
      title: 'MCP Dashboard',
      profile: 'mcp-app',
    })
  );

  assert.match(html, /data-testid="sandboxed-html-widget"/);
  assert.match(html, /MCP App/);
  assert.match(html, /<iframe[^>]*sandbox="allow-scripts"/);
  assert.doesNotMatch(html, /allow-same-origin/);
  assert.doesNotMatch(html, /allow-top-navigation/);
  assert.doesNotMatch(html, /allow-popups/);

  const emptyHtml = renderToStaticMarkup(React.createElement(SandboxedHtmlWidget, { html: '' }));
  assert.match(emptyHtml, /data-testid="sandboxed-html-widget-empty"/);
});

test('SandboxedHtmlWidget: JSON-RPC postMessage enforces source identity, height clamping (140..680), and safe links', async () => {
  const { default: HookWidget } = await import('../src/components/output/SandboxedHtmlWidget.jsx?hooktest=1');
  const harness = createHookHarness();
  globalThis.__DP_HOOK_HARNESS__ = harness;

  const listeners = new Map();
  const origWindow = globalThis.window;
  globalThis.window = {
    addEventListener(type, fn) {
      listeners.set(type, fn);
    },
    removeEventListener(type, fn) {
      if (listeners.get(type) === fn) listeners.delete(type);
    },
  };

  const widgetMessages = [];
  const openedLinks = [];
  const trustedIframeWindow = { id: 'trusted-iframe' };
  const attackerWindow = { id: 'attacker-window' };

  try {
    harness.beginRender();
    HookWidget({
      html: '<div>Widget</div>',
      initialHeight: 260,
      onWidgetMessage: (m) => widgetMessages.push(m),
      onOpenLink: (u) => openedLinks.push(u),
    });
    harness.refs[0].current = { contentWindow: trustedIframeWindow };
    for (const eff of harness.effects) eff();

    const handleMessage = listeners.get('message');
    assert.equal(typeof handleMessage, 'function', 'Widget must register window message handler');

    // Forged event.source must be ignored completely
    handleMessage({
      source: attackerWindow,
      data: { jsonrpc: '2.0', method: 'ui/notifications/size-changed', params: { height: 500 } },
    });
    assert.equal(harness.states[0], 260);

    // Non-JSON-RPC 2.0 must be ignored
    handleMessage({
      source: trustedIframeWindow,
      data: { jsonrpc: '1.0', method: 'ui/notifications/size-changed', params: { height: 500 } },
    });
    assert.equal(harness.states[0], 260);

    // Height clamping: below min (50 -> 140), above max (9999 -> 680), valid ceiling (412.2 -> 413), NaN/negative ignored
    handleMessage({
      source: trustedIframeWindow,
      data: { jsonrpc: '2.0', method: 'ui/notifications/size-changed', params: { height: 50 } },
    });
    assert.equal(harness.states[0], 140);

    handleMessage({
      source: trustedIframeWindow,
      data: { jsonrpc: '2.0', method: 'ui/notifications/size-changed', params: { height: 9999 } },
    });
    assert.equal(harness.states[0], 680);

    handleMessage({
      source: trustedIframeWindow,
      data: { jsonrpc: '2.0', method: 'ui/notifications/size-changed', params: { height: 412.2 } },
    });
    assert.equal(harness.states[0], 413);

    handleMessage({
      source: trustedIframeWindow,
      data: { jsonrpc: '2.0', method: 'ui/notifications/size-changed', params: { height: -20 } },
    });
    assert.equal(harness.states[0], 413);

    // ui/open-link blocks javascript: & data:, permits https:
    handleMessage({
      source: trustedIframeWindow,
      data: { jsonrpc: '2.0', method: 'ui/open-link', params: { url: 'javascript:alert(1)' } },
    });
    assert.deepEqual(openedLinks, []);
    assert.equal(harness.states[3].safe, false);

    handleMessage({
      source: trustedIframeWindow,
      data: { jsonrpc: '2.0', method: 'ui/open-link', params: { url: 'https://docs.python.org/3/' } },
    });
    assert.deepEqual(openedLinks, ['https://docs.python.org/3/']);
    assert.equal(harness.states[3].safe, true);

    // ui/message forwards string payload
    handleMessage({
      source: trustedIframeWindow,
      data: { jsonrpc: '2.0', method: 'ui/message', params: { text: 'Filter applied' } },
    });
    assert.deepEqual(widgetMessages, ['Filter applied']);
  } finally {
    delete globalThis.__DP_HOOK_HARNESS__;
    if (origWindow === undefined) delete globalThis.window;
    else globalThis.window = origWindow;
  }
});

// ---------------------------------------------------------------------------
// 2. Offline Apache ECharts + InteractiveChart SVG/ECharts Dual Path
// ---------------------------------------------------------------------------

test('EChartsCanvas: modular echarts/core registration without eval() and dark-theme plotlySpecToEChartsOption across 10 families', () => {
  const echartsSrc = fs.readFileSync(path.join(ROOT, 'src', 'components', 'output', 'EChartsCanvas.jsx'), 'utf8');
  assert.match(echartsSrc, /from\s+['"]echarts\/core['"]/);
  assert.match(echartsSrc, /echarts\.use\s*\(/);
  assert.doesNotMatch(echartsSrc, /from\s+['"]echarts['"]/);
  assert.doesNotMatch(echartsSrc, /\beval\s*\(|new\s+Function\s*\(/);

  const specs = {
    bar: { data: [{ type: 'bar', x: ['A', 'B'], y: [10, 20] }], layout: { title: 'Bar' } },
    histogram: { data: [{ type: 'histogram', x: [1, 2, 2, 3, 4, 5, 7, 9] }], layout: { title: 'Hist' } },
    scatter: { data: [{ type: 'scatter', mode: 'markers', x: [1, 2, 3], y: [4, 5, 6] }], layout: { title: 'Scatter' } },
    pie: { data: [{ type: 'pie', labels: ['X', 'Y'], values: [40, 60] }], layout: { title: 'Pie' } },
    box: { data: [{ type: 'box', x: ['G1', 'G1', 'G2', 'G2'], y: [10, 20, 5, 15] }], layout: { title: 'Box' } },
    heatmap: { data: [{ type: 'heatmap', x: ['c1', 'c2'], y: ['r1', 'r2'], z: [[1, 2], [3, 4]] }], layout: { title: 'Heat' } },
    funnel: { data: [{ type: 'funnel', y: ['Visit', 'Signup', 'Paid'], x: [1000, 300, 80] }], layout: { title: 'Funnel' } },
    treemap: {
      data: [{ type: 'treemap', labels: ['All', 'Cloud', 'OnPrem'], parents: ['', 'All', 'All'], values: [100, 70, 30] }],
      layout: { title: 'Treemap' },
    },
    radar: {
      data: [{ type: 'radar', theta: ['Precision', 'Recall', 'F1'], r: [0.9, 0.85, 0.87], name: 'RF' }],
      layout: { title: 'Radar' },
    },
    candlestick: {
      data: [{ type: 'candlestick', x: ['D1', 'D2'], open: [10, 12], close: [12, 11], low: [9, 10], high: [13, 14] }],
      layout: { title: 'OHLC' },
    },
  };

  for (const [kind, spec] of Object.entries(specs)) {
    const opt = plotlySpecToEChartsOption(spec);
    assert.ok(opt && Array.isArray(opt.series) && opt.series.length > 0, `Expected series for ${kind}`);
    assert.equal(opt.backgroundColor, 'transparent');
    JSON.stringify(opt);
  }

  // Adversarial empty/NaN/malformed specs must never crash
  assert.equal(plotlySpecToEChartsOption(null), null);
  assert.equal(plotlySpecToEChartsOption({}), null);
  assert.equal(plotlySpecToEChartsOption({ data: [] }), null);
  assert.equal(plotlySpecToEChartsOption({ data: [null, 'bad'] }), null);

  const nanHeat = plotlySpecToEChartsOption({
    data: [{ type: 'heatmap', x: ['a'], y: ['b'], z: [[Number.NaN, Infinity]] }],
  });
  assert.equal(nanHeat.series[0].data.length, 0);
  assert.equal(nanHeat.visualMap.min, 0);
  assert.equal(nanHeat.visualMap.max, 1);

  const emptyBox = plotlySpecToEChartsOption({
    data: [{ type: 'box', y: [Number.NaN, null] }],
  });
  assert.deepEqual(emptyBox.series[0].data, [[0, 0, 0, 0, 0]]);
});

test('InteractiveChart: preserves Playwright SVG hooks for bar/scatter and renders ECharts path for pie/heatmap/box/echartsOption', async () => {
  const barMarkup = renderToStaticMarkup(
    React.createElement(InteractiveChart, {
      spec: {
        data: [{ type: 'bar', name: 'Revenue', x: ['North', 'South'], y: [120, 80] }],
        layout: { title: 'Regional Revenue' },
      },
    })
  );
  assert.match(barMarkup, /class="interactive-chart-container"/);
  assert.match(barMarkup, /class="interactive-chart-svg"/);
  assert.match(barMarkup, /class="chart-bar-rect"/);

  const scatterMarkup = renderToStaticMarkup(
    React.createElement(InteractiveChart, {
      spec: {
        data: [{ type: 'scatter', mode: 'markers', name: 'Pts', x: [1, 2, 3], y: [10, 20, 30] }],
        layout: { title: 'Points' },
      },
    })
  );
  assert.match(scatterMarkup, /class="interactive-chart-svg"/);
  assert.match(scatterMarkup, /class="chart-point-circle"/);

  // Extended types and direct echartsOption must enter EChartsCanvas path (never empty/null)
  for (const props of [
    { spec: { data: [{ type: 'pie', labels: ['A', 'B'], values: [40, 60] }] }, title: 'Pie Chart' },
    { spec: { data: [{ type: 'heatmap', x: ['a', 'b'], y: ['r1'], z: [[1, 2]] }] }, title: 'Heat Chart' },
    { spec: { data: [{ type: 'box', y: [1, 2, 3, 4, 5] }] }, title: 'Box Chart' },
    { echartsOption: { series: [{ type: 'bar', data: [1, 2, 3] }] }, title: 'Native Option' },
  ]) {
    const markup = renderToStaticMarkup(React.createElement(InteractiveChart, props));
    assert.match(markup, /data-testid="interactive-chart-container"/);
    assert.match(markup, /data-testid="echarts-canvas-card"/);
    assert.match(markup, /data-testid="echarts-canvas"/);
    assert.doesNotMatch(markup, /No visual chart generated/);
  }

  // Verify zoomLevel wiring actually updates SVG width/height and percentage indicator
  const { default: HookInteractiveChart } = await import('../src/components/InteractiveChart.jsx?hooktest=1');
  const harness = createHookHarness();
  globalThis.__DP_HOOK_HARNESS__ = harness;
  try {
    const chartProps = {
      spec: { data: [{ type: 'bar', x: ['A', 'B'], y: [5, 10] }] },
      height: 300,
    };
    harness.beginRender();
    const tree1 = HookInteractiveChart(chartProps);
    const zoomInBtns = findElements(tree1, (el) => el.type === 'button' && el.props?.title === 'Zoom In');
    assert.equal(zoomInBtns.length, 1);
    zoomInBtns[0].props.onClick();

    harness.beginRender();
    const tree2 = HookInteractiveChart(chartProps);
    const svgs = findElements(tree2, (el) => el.type === 'svg' && el.props?.className === 'interactive-chart-svg');
    assert.equal(svgs.length, 1);
    assert.equal(svgs[0].props.style.width, '120%');
    assert.equal(svgs[0].props.style.height, 360);
  } finally {
    delete globalThis.__DP_HOOK_HARNESS__;
  }
});

// ---------------------------------------------------------------------------
// 3. Rich Markdown, GFM Tables, Offline KaTeX & Mermaid (formattedText + main)
// ---------------------------------------------------------------------------

test('formattedText & main.jsx: offline KaTeX CSS, links, fenced code blocks, currency vs math, XSS LaTeX, GFM tables, Mermaid', () => {
  const mainSrc = fs.readFileSync(path.join(ROOT, 'src', 'main.jsx'), 'utf8');
  assert.match(mainSrc, /import\s+['"]katex\/dist\/katex\.min\.css['"]/);

  // A. External links & omitted copiedKey (zero ReferenceError on ExternalLink/Check/Copy/copiedKey)
  const rendererDefault = createFormattedTextRenderer();
  const linkAndCodeHtml = renderToStaticMarkup(
    React.createElement(
      'div',
      null,
      rendererDefault('Read [Docs](https://example.com/guide) now.\n\n```python\nprint("hi")\n```')
    )
  );
  assert.match(linkAndCodeHtml, /href="https:\/\/example\.com\/guide"/);
  assert.match(linkAndCodeHtml, />Copy</);

  // B. Matching copiedKey switches label to Copied cleanly
  const matchingKey = 'md-code-0-python-11-print("hi")';
  const rendererCopied = createFormattedTextRenderer({ copiedKey: matchingKey });
  const copiedHtml = renderToStaticMarkup(
    React.createElement('div', null, rendererCopied('```python\nprint("hi")\n```'))
  );
  assert.match(copiedHtml, />Copied</);

  // C. Currency strings remain plain text while inline & display LaTeX render KaTeX
  const currencyHtml = renderToStaticMarkup(
    React.createElement('div', null, rendererDefault('Spend is between $100 and $200, or $50-$100 per seat.'))
  );
  assert.doesNotMatch(currencyHtml, /class="katex"/);
  assert.doesNotMatch(currencyHtml, /dp-math-inline/);
  assert.match(currencyHtml, /\$100 and \$200/);

  const mathHtml = renderToStaticMarkup(
    React.createElement(
      'div',
      null,
      rendererDefault('Energy is $E = mc^2$.\n\n$$\\sum_{i=1}^n x_i$$\n\n\\[ a^2 + b^2 = c^2 \\]')
    )
  );
  assert.match(mathHtml, /dp-math-inline/);
  assert.match(mathHtml, /dp-math-block/);
  assert.match(mathHtml, /class="katex"/);

  // D. Malformed / XSS LaTeX must be safely contained (trust: false blocks javascript: href)
  const xssMathHtml = renderToStaticMarkup(
    React.createElement(
      'div',
      null,
      rendererDefault('$\\href{javascript:alert(1)}{click}$ and $\\unclosed{macro')
    )
  );
  assert.doesNotMatch(xssMathHtml, /href="javascript:/i);
  assert.doesNotMatch(xssMathHtml, /<script/i);

  // E. GFM table containing pipes inside inline math $P(A | B)$ & inline code `x | y`
  const gfmTableMd = [
    '| Metric | Expression | Operator |',
    '| :--- | :---: | ---: |',
    '| Conditional | $P(A | B)$ | `x | y` |',
    '| Escaped | a \\| b | `ok` |',
  ].join('\n');
  const tableHtml = renderToStaticMarkup(React.createElement('div', null, rendererDefault(gfmTableMd)));
  assert.match(tableHtml, /<table\b/);
  assert.match(tableHtml, /<thead\b/);
  assert.match(tableHtml, /<tbody\b/);
  assert.equal((tableHtml.match(/<th\b/g) || []).length, 3);
  assert.equal((tableHtml.match(/<td\b/g) || []).length, 6);
  assert.match(tableHtml, /class="katex"/);
  assert.match(tableHtml, /x \| y/);

  // F. Mermaid diagram card resolves nodes & edges safely
  const mermaidMd = [
    '```mermaid',
    'flowchart LR',
    '  A[Ingest CSV] -->|validate| B(Clean Nulls)',
    '  B --> C{Train Model}',
    '```',
  ].join('\n');
  const mermaidHtml = renderToStaticMarkup(React.createElement('div', null, rendererDefault(mermaidMd)));
  assert.match(mermaidHtml, /class="dp-mermaid-card"/);
  assert.match(mermaidHtml, /3 nodes, 2 edges/);
  assert.match(mermaidHtml, /Ingest CSV → Clean Nulls \(validate\)/);
  assert.doesNotMatch(mermaidHtml, /<script/i);
});

// ---------------------------------------------------------------------------
// 4. Universal Block Renderers, Stream Adapter, Store & Integration Contracts
// ---------------------------------------------------------------------------

test('workflowStore & runStreamClient: APPEND_ARTIFACT idempotent upsert, CLEAR_ARTIFACTS, unknown_blob unsupported, and universal presentation', () => {
  let state = initialWorkflowState;
  state = workflowReducer(state, {
    type: 'APPEND_ARTIFACT',
    payload: { artifact_id: 'art_1', title: 'First Chart', display_bundle: [{ mime: 'application/vnd.echarts+json', data: {} }] },
  });
  state = workflowReducer(state, {
    type: 'APPEND_ARTIFACT',
    payload: { artifact_id: 'art_2', title: 'Diff Patch', diff: '--- a/x\n+++ b/x\n' },
  });
  // Idempotent upsert by artifact_id updates in place without duplicating
  state = workflowReducer(state, {
    type: 'APPEND_ARTIFACT',
    payload: { artifact_id: 'art_1', title: 'Updated Chart' },
  });
  state = workflowReducer(state, { type: 'APPEND_ARTIFACT', payload: null });

  assert.equal(state.artifacts.length, 2);
  assert.equal(state.artifacts[0].artifact_id, 'art_1');
  assert.equal(state.artifacts[0].title, 'Updated Chart');
  assert.equal(state.artifacts[1].artifact_id, 'art_2');

  state = workflowReducer(state, { type: 'CLEAR_ARTIFACTS' });
  assert.deepEqual(state.artifacts, []);

  // unknown_blob MUST remain unsupported: true even with opaque payload fields
  const unsup = artifactDocToPresentation({
    artifact_id: 'art_unk',
    run_id: 'run_1',
    artifact_type: 'unknown_blob',
    title: 'Opaque Payload',
    content: { opaque_bytes: 'deadbeef', diff: 'not-to-be-treated-as-supported' },
  });
  assert.equal(unsup.unsupported, true);
  assert.equal(unsup.raw_content.opaque_bytes, 'deadbeef');

  // Rich universal artifact doc mapping
  const richPres = artifactDocToPresentation({
    artifact_id: 'art_rich',
    run_id: 'run_1',
    artifact_type: 'document',
    title: 'Workbook',
    content: {
      display_bundle: [{ mime: 'application/vnd.datapilot.document+json', kind: 'document', priority: 88, data: { format: 'xlsx' } }],
      echarts_option: { series: [{ type: 'bar', data: [1, 2] }] },
      html_sandbox: { html: '<p>Hi</p>' },
      diff: '--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-a\n+b\n',
      document_preview: { format: 'xlsx', sheets: ['S1'], active_sheet: 'S1', columns: ['a'], sample_rows: [{ a: 1 }] },
      web_search: { query_sent: 'test', results: [{ title: 'T', url: 'https://example.com' }] },
      download_url: '/api/chat/download-artifact-file?path=x.csv',
    },
  });
  assert.equal(richPres.unsupported, false);
  assert.equal(richPres.display_bundle.length, 1);
  assert.ok(richPres.echarts_option);
  assert.ok(richPres.html_sandbox);
  assert.ok(richPres.diff);
  assert.ok(richPres.document_preview);
  assert.ok(richPres.web_search);
  assert.equal(richPres.download_url, '/api/chat/download-artifact-file?path=x.csv');
});

test('UniversalBlockRenderers & ResultPanel Run Canvas: renders all block types and multi-artifact stack without overwrite', () => {
  const bundleHtml = renderToStaticMarkup(
    React.createElement(DisplayBundleRenderer, {
      bundle: [
        { mime: 'text/html;profile=mcp-app', kind: 'mcp_app', priority: 95, data: { html: '<p>App</p>' } },
        { mime: 'application/vnd.datapilot.diff+json', kind: 'diff', priority: 92, data: { diff: '--- a/x\n+++ b/x\n@@ -1 +1 @@\n-1\n+2\n' } },
        { mime: 'application/vnd.datapilot.file+json', kind: 'file', priority: 90, data: { filename: 'out.csv', format: 'csv', sha256: 'a'.repeat(64), download_url: '/api/chat/download-artifact-file?path=out.csv' } },
        { mime: 'application/vnd.datapilot.document+json', kind: 'document', priority: 88, data: { format: 'pdf', total_pages: 1, pages: [{ page: 1, text: 'Summary text' }] } },
        { mime: 'application/vnd.datapilot.web+json', kind: 'web', priority: 86, data: { web_search: { query_sent: 'pandas', results: [{ title: 'XSS', url: 'javascript:alert(1)' }, { title: 'Docs', url: 'https://pandas.pydata.org' }] } } },
        { mime: 'application/vnd.datapilot.metrics+json', kind: 'metrics', priority: 78, data: { metrics: { accuracy: 0.94 } } },
      ],
    })
  );
  assert.match(bundleHtml, /data-testid="sandboxed-html-widget"/);
  assert.match(bundleHtml, /data-testid="diff-block-renderer"/);
  assert.match(bundleHtml, /data-testid="file-download-card"/);
  assert.match(bundleHtml, /data-testid="document-preview-pdf"/);
  assert.match(bundleHtml, /data-testid="web-search-renderer"/);
  assert.match(bundleHtml, /data-testid="metrics-matrix-renderer"/);
  assert.doesNotMatch(bundleHtml, /href="javascript:/i);

  // Direct standalone unit SSR checks for each universal block renderer & empty guards
  const echartsEmpty = renderToStaticMarkup(React.createElement(EChartsCanvas, { option: null, spec: null }));
  assert.match(echartsEmpty, /data-testid="echarts-canvas-empty"/);

  const xlsxDocHtml = renderToStaticMarkup(
    React.createElement(DocumentPreviewRenderer, {
      doc: {
        format: 'xlsx',
        path: 'workbook.xlsx',
        sheets: ['Orders', 'Summary'],
        active_sheet: 'Orders',
        columns: ['order_id', 'total'],
        sample_rows: [{ order_id: 1, total: 99.5 }],
      },
    })
  );
  assert.match(xlsxDocHtml, /data-testid="document-preview-xlsx"/);
  assert.match(xlsxDocHtml, /Orders/);
  assert.match(xlsxDocHtml, /Summary/);

  const parquetDocHtml = renderToStaticMarkup(
    React.createElement(DocumentPreviewRenderer, {
      doc: {
        format: 'parquet',
        path: 'events.parquet',
        row_count: 10,
        column_count: 1,
        schema: [{ name: 'ts', dtype: 'timestamp' }],
        columns: ['ts'],
        sample_rows: [{ ts: '2025-01-01' }],
      },
    })
  );
  assert.match(parquetDocHtml, /data-testid="document-preview-parquet"/);

  const webPageHtml = renderToStaticMarkup(
    React.createElement(WebCitationRenderer, {
      webPage: { url: 'https://duckdb.org', content: 'OLAP SQL engine', truncated: true },
    })
  );
  assert.match(webPageHtml, /data-testid="web-page-renderer"/);
  assert.match(webPageHtml, /Truncated/);

  const standaloneDiffHtml = renderToStaticMarkup(React.createElement(DiffBlockRenderer, { diff: '--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n' }));
  assert.match(standaloneDiffHtml, /data-testid="diff-block-renderer"/);

  const standaloneFileHtml = renderToStaticMarkup(
    React.createElement(FileDownloadCardRenderer, {
      file: { filename: 'metrics.csv', format: 'csv', size_bytes: 2048, receipt_id: 'r_1', download_url: '/api/chat/download-artifact-file?path=metrics.csv' },
    })
  );
  assert.match(standaloneFileHtml, /data-testid="file-download-card"/);

  const standaloneMetricsHtml = renderToStaticMarkup(
    React.createElement(MetricsMatrixRenderer, {
      metrics: { f1: 0.91 },
      leaderboard: [{ algorithm: 'rf', f1: 0.91 }, { algorithm: 'gb', f1: 0.93 }],
      matrix: [[12, 1], [2, 15]],
      cvFolds: [0.9, 0.92],
      residualDiagnostics: { rmse: 0.12 },
      thresholdTuning: { baseline_threshold: 0.5, brier_score: 0.04, roc_auc: 0.97, pr_auc: 0.96 },
    })
  );
  assert.match(standaloneMetricsHtml, /data-testid="metrics-matrix-renderer"/);

  const jsonTreeHtml = renderToStaticMarkup(
    React.createElement(JsonTreeRenderer, { data: { ok: true, count: 3, nested: { a: 'x' } } })
  );
  assert.match(jsonTreeHtml, /data-testid="json-tree-renderer"/);

  // ResultPanel Run Canvas renders multiple stacked artifacts simultaneously + unsupported alert
  const multiArtifacts = [
    {
      artifact_id: 'art_chart',
      artifact_type: 'chart',
      title: 'Sales Chart',
      display_bundle: [{ mime: 'application/vnd.echarts+json', kind: 'echarts', priority: 85, data: { series: [{ type: 'bar', data: [1, 2] }] } }],
    },
    {
      artifact_id: 'art_diff',
      artifact_type: 'diff',
      title: 'Patch Diff',
      display_bundle: [{ mime: 'application/vnd.datapilot.diff+json', kind: 'diff', priority: 92, data: { diff: '--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n+new\n' } }],
    },
    {
      artifact_id: 'art_unknown',
      artifact_type: 'unknown_blob',
      title: 'Opaque Blob',
      unsupported: true,
      raw_content: { raw_hex: 'cafebabe' },
    },
  ];
  const canvasHtml = renderToStaticMarkup(
    React.createElement(ResultPanel, {
      executionRecord: multiArtifacts[0],
      artifacts: multiArtifacts,
    })
  );
  assert.match(canvasHtml, /Run Canvas/);
  assert.match(canvasHtml, /data-testid="run-canvas-tab"/);
  assert.match(canvasHtml, /data-testid="run-canvas-card-0"/);
  assert.match(canvasHtml, /data-testid="run-canvas-card-1"/);
  assert.match(canvasHtml, /data-testid="run-canvas-card-2"/);
  assert.match(canvasHtml, /Unsupported Format/);
  assert.match(canvasHtml, /data-testid="echarts-canvas-card"/);
  assert.match(canvasHtml, /data-testid="diff-block-renderer"/);
});

test('Security CSP & Phase 29 Integration Contracts: no unsafe-eval, Run Canvas & AICoPilot hooks, and frozen App.jsx Home checksum', () => {
  const indexHtml = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  assert.doesNotMatch(indexHtml, /unsafe-eval/i, 'index.html CSP must forbid unsafe-eval');

  const resultPanelSrc = fs.readFileSync(path.join(ROOT, 'src', 'components', 'ResultPanel.jsx'), 'utf8');
  assert.match(resultPanelSrc, /Run Canvas/);
  assert.match(resultPanelSrc, /DisplayBundleRenderer/);

  const copilotSrc = fs.readFileSync(path.join(ROOT, 'src', 'components', 'AICoPilot.jsx'), 'utf8');
  assert.match(copilotSrc, /DisplayBundleRenderer/);
  assert.match(copilotSrc, /copiedKey/);
  assert.match(copilotSrc, /inlineArtifactCache|handleToggleInlineArtifact/);

  const appSrc = fs.readFileSync(path.join(ROOT, 'src', 'App.jsx'), 'utf8').replace(/\r\n/g, '\n');
  assert.match(appSrc, /APPEND_ARTIFACT/);
  assert.match(appSrc, /CLEAR_ARTIFACTS/);

  const startMarker = '{/* VIEW 1: HOME (3-Column AI Data Science Workspace) */}';
  const endMarker = '{/* VIEW 2: DATA GRID PREVIEW */}';
  const startIdx = appSrc.indexOf(startMarker);
  const endIdx = appSrc.indexOf(endMarker);
  assert.ok(startIdx >= 0 && endIdx > startIdx, 'Frozen Home markers must exist in src/App.jsx');
  const homeBlock = appSrc.slice(startIdx, endIdx);
  const computedSha = crypto.createHash('sha256').update(homeBlock, 'utf8').digest('hex');
  assert.equal(
    computedSha,
    '5f20c6b2e17b1cfc00cbabdfb00aa5e7d43a76f019691e083ffaed6deaf4ab7f',
    `App.jsx Home block altered unexpectedly during Phase 29! Got ${computedSha}`
  );
  assert.match(homeBlock, /<CodePanel\b/);
  assert.match(homeBlock, /<ResultPanel\b/);
  assert.match(homeBlock, /<AICoPilot\b/);
});
