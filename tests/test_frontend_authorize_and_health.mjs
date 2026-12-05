import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { extractDatasetFilePathFromQuery } from '../src/utils/datasetPathExtractor.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const appSource = fs.readFileSync(path.join(root, 'src', 'App.jsx'), 'utf8');

test('extractDatasetFilePathFromQuery extracts bounded dataset paths across platforms and prose', () => {
  const positiveCases = [
    ['C:\\data\\sales.csv aur trends dikha', 'C:\\data\\sales.csv'],
    ['"C:\\My Folder\\sales 2026.csv" summarize', 'C:\\My Folder\\sales 2026.csv'],
    ["'D:/data/q4.parquet' summarize", 'D:/data/q4.parquet'],
    ['./data/q1.parquet check', './data/q1.parquet'],
    ['~/Downloads/fin.xlsx analyze', '~/Downloads/fin.xlsx'],
    ['..\\sales.csv summarize', '..\\sales.csv'],
    ['\\\\nas\\bi\\orders.db test', '\\\\nas\\bi\\orders.db'],
    ['"/var/my data/events.json" inspect', '/var/my data/events.json'],
    ['Please inspect /data/sales.tsv now', '/data/sales.tsv'],
    ['Load D:\\warehouse\\metrics.pq and summarize', 'D:\\warehouse\\metrics.pq'],
    ['Check C:\\db\\ledger.sqlite for anomalies', 'C:\\db\\ledger.sqlite'],
    ['Analyze C:\\legacy\\report.XLS', 'C:\\legacy\\report.XLS'],
    ['"C:\\Users\\O\'Brien\\sales.CSV" check', "C:\\Users\\O'Brien\\sales.CSV"],
    ['"\\\\nas\\My Share\\orders.db" inspect', '\\\\nas\\My Share\\orders.db'],
    ['Check (C:\\data\\sales(1).csv) quickly', 'C:\\data\\sales(1).csv'],
    ['Load C:\\data\\sales.csv, please.', 'C:\\data\\sales.csv'],
    ['"Analyze C:\\data\\sales.csv"', 'C:\\data\\sales.csv'],
  ];

  for (const [query, expected] of positiveCases) {
    assert.equal(
      extractDatasetFilePathFromQuery(query),
      expected,
      `Expected ${expected} for query: ${query}`
    );
  }
});

test('extractDatasetFilePathFromQuery rejects folders, non-dataset files, URLs, bare filenames, and hostile inputs', () => {
  const negativeCases = [
    'C:\\Users\\Mr\\Desktop\\DropPrint check kr kitni files h',
    'C:\\Users\\Mr\\Desktop\\DropPrint\\',
    '/tmp/logs/',
    '\\\\nas\\share\\folder',
    'C:\\docs\\report.pdf read',
    'C:\\scripts\\app.py',
    'C:\\notes\\readme.txt summarize',
    'C:\\data\\sales.csv.bak',
    'C:\\data\\sales.csv.gz',
    'C:\\data\\sales.csv\\readme.txt',
    '"C:\\data\\sales.csv\\readme.txt"',
    'C:\\.csv',
    './.csv',
    '/.csv',
    'C:\\data\\..csv',
    '"C:\\My Folder\\   .csv"',
    'summarize sales.csv',
    'check active data.json columns',
    'https://example.com/data/sales.csv',
    'http://localhost:8011/api/sales.json',
    'file:///C:/data/sales.csv',
    's3://bucket/data.parquet',
    "'; DROP TABLE users; --",
    '<script>alert(1)</script>',
    'C:\\data\\bad|file.csv',
    'C:\\data\\wild*.csv',
    'C:\\data\\sales.csv\x00.txt',
    '',
    '   \t\n  ',
    null,
    undefined,
    123,
    {},
    ['C:\\data\\sales.csv'],
  ];

  for (const query of negativeCases) {
    assert.equal(
      extractDatasetFilePathFromQuery(query),
      null,
      `Expected null for adversarial input: ${String(query)}`
    );
  }
});

test('extractDatasetFilePathFromQuery handles deep folder prefix + misleading .csv segment without backtracking stall', () => {
  const adversarial = 'C:\\\\' + 'a\\\\'.repeat(5000) + 'foo.csv/bar.txt';
  const startMs = Date.now();
  const result = extractDatasetFilePathFromQuery(adversarial);
  const elapsedMs = Date.now() - startMs;
  assert.equal(result, null);
  assert.ok(elapsedMs < 100, `Expected fast rejection, took ${elapsedMs}ms`);
});

test('App.jsx uses extractDatasetFilePathFromQuery instead of greedy path regex in handleSubmitQuery', () => {
  assert.match(
    appSource,
    /import\s*\{\s*extractDatasetFilePathFromQuery\s*\}\s*from\s*['"]\.\/utils\/datasetPathExtractor['"]/,
    'App.jsx must import extractDatasetFilePathFromQuery'
  );

  const submitStart = appSource.indexOf('const handleSubmitQuery = async');
  assert.ok(submitStart >= 0, 'handleSubmitQuery must exist in App.jsx');
  const submitSlice = appSource.slice(submitStart, submitStart + 2500);

  assert.match(
    submitSlice,
    /extractDatasetFilePathFromQuery\(query\)/,
    'handleSubmitQuery must call extractDatasetFilePathFromQuery(query)'
  );
  assert.doesNotMatch(
    submitSlice,
    /\(\?:[^)]*\[A-Za-z\]:\[\\\\\/\]/,
    'handleSubmitQuery must not retain the old greedy path regex'
  );
});

test('App.jsx shares hydrateConnectedDataset across handleConnect and DBConnectionModal without bogus authorize-source call', () => {
  assert.match(
    appSource,
    /const\s+hydrateConnectedDataset\s*=\s*useCallback\(/,
    'App.jsx must define shared hydrateConnectedDataset helper'
  );

  const connectStart = appSource.indexOf('const handleConnect = async');
  assert.ok(connectStart >= 0, 'handleConnect must exist in App.jsx');
  const connectEnd = appSource.indexOf('const handleDisconnect = async', connectStart);
  assert.ok(connectEnd > connectStart, 'handleDisconnect must follow handleConnect');
  const handleConnectBody = appSource.slice(connectStart, connectEnd);
  assert.match(
    handleConnectBody,
    /hydrateConnectedDataset\(/,
    'handleConnect must delegate state hydration to hydrateConnectedDataset'
  );

  const dbModalMatch = appSource.match(/<DBConnectionModal[\s\S]*?\/>/);
  assert.ok(dbModalMatch, 'App.jsx must render DBConnectionModal');
  const dbModalJsx = dbModalMatch[0];
  assert.match(
    dbModalJsx,
    /hydrateConnectedDataset\(/,
    'DBConnectionModal onImportSuccess must hydrate directly via hydrateConnectedDataset'
  );
  assert.doesNotMatch(
    dbModalJsx,
    /handleConnect\s*\(/,
    'DBConnectionModal onImportSuccess must not pass dataset name back into handleConnect'
  );
});

test('App.jsx health polling uses backendLifecycleRef, visibility gating, 15s steady interval, and [workflowDispatch] deps', () => {
  assert.match(
    appSource,
    /const\s+backendLifecycleRef\s*=\s*useRef\(backendLifecycle\)/,
    'App.jsx must declare backendLifecycleRef'
  );

  const healthStart = appSource.indexOf('// 1. Health Check Polling');
  assert.ok(healthStart >= 0, 'Health Check Polling comment marker must exist');
  const healthEnd = appSource.indexOf('// Fetch Table Preview Data', healthStart);
  assert.ok(healthEnd > healthStart, 'Health Check Polling block must be bounded');
  const healthBlock = appSource.slice(healthStart, healthEnd);

  assert.match(healthBlock, /backendLifecycleRef\.current\s*===\s*['"]starting['"]/, 'reportUnavailable must read backendLifecycleRef.current');
  assert.match(healthBlock, /document\.hidden/, 'Health polling must skip ticks while document.hidden is true');
  assert.match(healthBlock, /visibilitychange/, 'Health polling must listen for visibilitychange to resume cleanly');
  assert.match(healthBlock, /scheduleNext\(15000\)/, 'Steady-state connected poll interval must be 15000 ms');
  assert.match(healthBlock, /scheduleNext\(800\)/, 'Offline/starting retry interval must remain 800 ms');
  assert.doesNotMatch(healthBlock, /await\s+getAuthHeaders\s*\(/, 'Synchronous getAuthHeaders() should not be awaited in health polling');
  assert.match(
    healthBlock,
    /\},\s*\[workflowDispatch\]\s*\);/,
    'Health polling useEffect dependency array must be [workflowDispatch] only (no backendLifecycle)'
  );
});
