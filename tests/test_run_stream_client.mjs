import assert from 'node:assert/strict';
import fs from 'node:fs';
import { streamCopilotRun, artifactDocToPresentation } from '../src/utils/runStreamClient.js';
import { initialWorkflowState, workflowReducer } from '../src/state/workflowStore.js';

function makeSseResponse(chunks, status = 200) {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const c of chunks) {
        controller.enqueue(encoder.encode(c));
      }
      controller.close();
    },
  });
  return new Response(stream, { status, headers: { 'Content-Type': 'text/event-stream' } });
}

// 1. Ordered + duplicate event_id deduplication + stale post-terminal rejection
{
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"e1","event_type":"run_started","run_id":"r1","seq":1}\n\n',
      'event: run_started\ndata: {"event_id":"e1","event_type":"run_started","run_id":"r1","seq":1}\n\n',
      'event: token\ndata: {"event_type":"token","text":"Hello"}\n\n',
      'event: run_completed\ndata: {"event_id":"e2","event_type":"run_completed","run_id":"r1","seq":2}\n\n',
      'event: tool_call_started\ndata: {"event_id":"e3","event_type":"tool_call_started","run_id":"r1","seq":3}\n\n',
      'event: final\ndata: {"type":"final","run_id":"r1","status":"SUCCEEDED","decision":"converse","response":"Hello"}\n\n',
    ]);

  const seen = [];
  const finalObj = await streamCopilotRun({
    apiBase: 'http://localhost:8000',
    headers: {},
    body: { query: 'hi' },
    onEvent: (ev) => seen.push(ev.event_type),
  });
  globalThis.fetch = origFetch;

  assert.deepEqual(seen, ['run_started', 'token', 'run_completed', 'final']);
  assert.equal(finalObj.response, 'Hello');
}

// 2. Interrupted stream without terminal event throws explicitly
{
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"e1","event_type":"run_started","run_id":"r2","seq":1}\n\n',
    ]);
  await assert.rejects(
    () => streamCopilotRun({ apiBase: 'http://localhost:8000', headers: {}, body: { query: 'hi' } }),
    /STREAM_INTERRUPTED/
  );
  globalThis.fetch = origFetch;
}

// 3. Invalid JSON SSE event throws INVALID_EVENT_PAYLOAD
{
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => makeSseResponse(['event: token\ndata: {bad-json\n\n']);
  await assert.rejects(
    () => streamCopilotRun({ apiBase: 'http://localhost:8000', headers: {}, body: { query: 'hi' } }),
    /INVALID_EVENT_PAYLOAD/
  );
  globalThis.fetch = origFetch;
}

// 4. Artifact adapter: supported SQL table + unsupported type explicit state
{
  const pres = artifactDocToPresentation({
    artifact_id: 'art_1',
    run_id: 'r1',
    artifact_type: 'sql_result',
    title: 'Row Count',
    content: { table: [{ n: 3 }], columns: ['n'], row_count: 1, sql: 'SELECT 3 AS n' },
  });
  assert.equal(pres.unsupported, false);
  assert.equal(pres.output_tables[0].rows[0].n, 3);
  assert.equal(pres.reproducible_code, 'SELECT 3 AS n');

  const unsup = artifactDocToPresentation({
    artifact_id: 'art_2',
    run_id: 'r1',
    artifact_type: 'unknown_blob',
    title: 'Binary Blob',
    content: { blob: 'xyz' },
  });
  assert.equal(unsup.unsupported, true);
  assert.equal(unsup.raw_content.blob, 'xyz');
}

// 5. Checkpointed run_paused + PAUSED final status treated cleanly as terminal pause state
{
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"p1","event_type":"run_started","run_id":"r_pause_1","seq":1}\n\n',
      'event: tool_call_started\ndata: {"event_id":"p2","event_type":"tool_call_started","run_id":"r_pause_1","step_id":"step_1","tool_id":"query_sql","seq":2}\n\n',
      'event: tool_call_completed\ndata: {"event_id":"p3","event_type":"tool_call_completed","run_id":"r_pause_1","step_id":"step_1","tool_id":"query_sql","payload":{"ok":true},"seq":3}\n\n',
      'event: run_paused\ndata: {"event_id":"p4","event_type":"run_paused","run_id":"r_pause_1","task_status":"paused","payload":{"message":"Execution paused at safe checkpoint.","checkpoint":{"turn":2,"executed_steps":1}},"seq":4}\n\n',
      'event: tool_call_started\ndata: {"event_id":"p5","event_type":"tool_call_started","run_id":"r_pause_1","step_id":"step_2","tool_id":"clean_nulls","seq":5}\n\n',
      'event: final\ndata: {"type":"final","run_id":"r_pause_1","status":"PAUSED","decision":"paused","response":"Execution paused at safe checkpoint.","checkpoint":{"turn":2,"executed_steps":1}}\n\n',
    ]);

  const seen = [];
  const finalObj = await streamCopilotRun({
    apiBase: 'http://localhost:8000',
    headers: {},
    body: { query: 'run and pause' },
    onEvent: (ev) => seen.push(ev.event_type),
  });
  globalThis.fetch = origFetch;

  assert.deepEqual(seen, ['run_started', 'tool_call_started', 'tool_call_completed', 'run_paused', 'final']);
  assert.equal(finalObj.status, 'PAUSED');
  assert.equal(finalObj.decision, 'paused');
  assert.equal(finalObj.checkpoint.turn, 2);
}

// 6. run_paused without trailing final still resolves cleanly with PAUSED status (no STREAM_INTERRUPTED)
{
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"p1","event_type":"run_started","run_id":"r_pause_2","seq":1}\n\n',
      'event: run_paused\ndata: {"event_id":"p2","event_type":"run_paused","run_id":"r_pause_2","task_status":"paused","payload":{"answer":"Paused safely at turn 1.","checkpoint":{"turn":1,"executed_steps":0}},"seq":2}\n\n',
    ]);

  const finalObj = await streamCopilotRun({
    apiBase: 'http://localhost:8000',
    headers: {},
    body: { query: 'pause before turn' },
  });
  globalThis.fetch = origFetch;

  assert.equal(finalObj.status, 'PAUSED');
  assert.equal(finalObj.decision, 'paused');
  assert.equal(finalObj.response, 'Paused safely at turn 1.');
  assert.equal(finalObj.checkpoint.turn, 1);
}

// 7. Step-level step_failed (with step_id) preserves subsequent recovery tokens + run_completed + final
{
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"f1","event_type":"run_started","run_id":"r_fail_step","seq":1}\n\n',
      'event: tool_call_started\ndata: {"event_id":"f2","event_type":"tool_call_started","run_id":"r_fail_step","step_id":"step_1","tool_id":"query_sql","payload":{"arguments":{"query":"SELECT bad FROM df"}},"seq":2}\n\n',
      'event: step_failed\ndata: {"event_id":"f3","event_type":"step_failed","run_id":"r_fail_step","step_id":"step_1","tool_id":"query_sql","status":"failed","payload":{"ok":false,"arguments":{"query":"SELECT bad FROM df"},"error":"bad missing"},"seq":3}\n\n',
      'event: token\ndata: {"event_type":"token","run_id":"r_fail_step","text":"Query failed on missing column."}\n\n',
      'event: run_completed\ndata: {"event_id":"f4","event_type":"run_completed","run_id":"r_fail_step","seq":4}\n\n',
      'event: final\ndata: {"type":"final","run_id":"r_fail_step","status":"SUCCEEDED","decision":"execute","response":"Query failed on missing column."}\n\n',
    ]);

  const seen = [];
  const finalObj = await streamCopilotRun({
    apiBase: 'http://localhost:8000',
    headers: {},
    body: { query: 'select bad' },
    onEvent: (ev) => seen.push(ev.event_type),
  });
  globalThis.fetch = origFetch;

  assert.deepEqual(seen, ['run_started', 'tool_call_started', 'step_failed', 'token', 'run_completed', 'final']);
  assert.equal(finalObj.status, 'SUCCEEDED');
}

// 8. Run-level fatal step_failed (without step_id) acts as terminal failure cleanly
{
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"rf1","event_type":"run_started","run_id":"r_fatal","seq":1}\n\n',
      'event: step_failed\ndata: {"event_id":"rf2","event_type":"step_failed","run_id":"r_fatal","status":"failed","task_status":"failed","payload":{"error_code":"STREAM_ERROR","error_message":"Engine crashed"},"seq":2}\n\n',
    ]);

  const finalObj = await streamCopilotRun({
    apiBase: 'http://localhost:8000',
    headers: {},
    body: { query: 'crash' },
  });
  globalThis.fetch = origFetch;

  assert.equal(finalObj.status, 'FAILED');
  assert.equal(finalObj.error_code, 'STREAM_ERROR');
  assert.equal(finalObj.response, 'Engine crashed');
}

// 9. Dynamic 1..N steps_updated (7 steps), deduplication, and post-terminal gating
{
  const origFetch = globalThis.fetch;
  const sevenSteps = [
    { title: 'Inspect schema', status: 'done' },
    { title: 'Profile missing values', status: 'done' },
    { title: 'Detect leakage', status: 'skipped' },
    { title: 'Compute subgroup survival', status: 'in_progress' },
    { title: 'Run hypothesis test', status: 'pending' },
    { title: 'Synthesize executive summary', status: 'pending' },
    { title: 'Generate audit receipt', status: 'pending' },
  ];
  const updatedSevenSteps = sevenSteps.map((s, idx) =>
    idx <= 5 ? { ...s, status: idx === 2 ? 'skipped' : 'done' } : { ...s, status: 'done' }
  );
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"st1","event_type":"run_started","run_id":"r_steps","seq":1}\n\n',
      `event: steps_updated\ndata: ${JSON.stringify({ event_id: 'st2', event_type: 'steps_updated', run_id: 'r_steps', seq: 2, payload: { steps: sevenSteps } })}\n\n`,
      `event: steps_updated\ndata: ${JSON.stringify({ event_id: 'st2', event_type: 'steps_updated', run_id: 'r_steps', seq: 2, payload: { steps: sevenSteps } })}\n\n`,
      `event: steps_updated\ndata: ${JSON.stringify({ event_id: 'st3', event_type: 'steps_updated', run_id: 'r_steps', seq: 3, payload: { steps: updatedSevenSteps } })}\n\n`,
      'event: run_completed\ndata: {"event_id":"st4","event_type":"run_completed","run_id":"r_steps","seq":4}\n\n',
      'event: steps_updated\ndata: {"event_id":"st_late","event_type":"steps_updated","run_id":"r_steps","seq":5,"payload":{"steps":[{"title":"Stale step","status":"failed"}]}}\n\n',
      'event: final\ndata: {"type":"final","run_id":"r_steps","status":"SUCCEEDED","decision":"execute","response":"All 7 stages completed."}\n\n',
    ]);

  const seen = [];
  const finalObj = await streamCopilotRun({
    apiBase: 'http://localhost:8000',
    headers: {},
    body: { query: 'run 7 dynamic steps' },
    onEvent: (ev) => seen.push(ev.event_type),
  });
  globalThis.fetch = origFetch;

  assert.deepEqual(seen, ['run_started', 'steps_updated', 'steps_updated', 'run_completed', 'final']);
  assert.equal(finalObj.status, 'SUCCEEDED');
  assert.equal(finalObj.steps.length, 7);
  assert.equal(finalObj.steps[2].status, 'skipped');
  assert.equal(finalObj.steps[6].title, 'Generate audit receipt');
  assert.equal(finalObj.steps[6].status, 'done');
}

// 10. Parallel subagents (subagent_started / subagent_completed / subagent_failed) do not prematurely terminate parent run
{
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"sa1","event_type":"run_started","run_id":"r_sub","seq":1}\n\n',
      'event: subagent_started\ndata: {"event_id":"sa2","event_type":"subagent_started","run_id":"r_sub","worker_id":"w1","role":"eda_worker","objective":"Profile nulls","seq":2}\n\n',
      'event: subagent_started\ndata: {"event_id":"sa3","event_type":"subagent_started","run_id":"r_sub","worker_id":"w2","role":"sql_worker","objective":"Run DuckDB check","seq":3}\n\n',
      'event: subagent_completed\ndata: {"event_id":"sa4","event_type":"subagent_completed","run_id":"r_sub","worker_id":"w1","role":"eda_worker","status":"SUCCEEDED","latency_ms":42.5,"seq":4}\n\n',
      'event: subagent_failed\ndata: {"event_id":"sa5","event_type":"subagent_failed","run_id":"r_sub","worker_id":"w2","role":"sql_worker","status":"FAILED","error_code":"SQL_ERROR","error":"Missing column foo","latency_ms":18.1,"seq":5}\n\n',
      'event: token\ndata: {"event_type":"token","run_id":"r_sub","text":"EDA succeeded; SQL worker reported missing column foo."}\n\n',
      'event: run_completed\ndata: {"event_id":"sa6","event_type":"run_completed","run_id":"r_sub","seq":6}\n\n',
      'event: final\ndata: {"type":"final","run_id":"r_sub","status":"SUCCEEDED","decision":"execute","response":"EDA succeeded; SQL worker reported missing column foo."}\n\n',
    ]);

  const seen = [];
  const finalObj = await streamCopilotRun({
    apiBase: 'http://localhost:8000',
    headers: {},
    body: { query: 'parallel check' },
    onEvent: (ev) => seen.push(ev.event_type),
  });
  globalThis.fetch = origFetch;

  assert.deepEqual(seen, [
    'run_started',
    'subagent_started',
    'subagent_started',
    'subagent_completed',
    'subagent_failed',
    'token',
    'run_completed',
    'final',
  ]);
  assert.equal(finalObj.status, 'SUCCEEDED');
  assert.equal(finalObj.subagents.length, 2);
  assert.equal(finalObj.subagents[0].role, 'eda_worker');
  assert.equal(finalObj.subagents[0].status, 'completed');
  assert.equal(finalObj.subagents[1].role, 'sql_worker');
  assert.equal(finalObj.subagents[1].status, 'failed');
  assert.equal(finalObj.subagents[1].error, 'Missing column foo');
}

// 11. Structured clarification_required SSE + final decision='clarify' preserves clarification & candidate_columns
{
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"c1","event_type":"run_started","run_id":"r_clar","seq":1}\n\n',
      'event: clarification_required\ndata: {"event_id":"c2","event_type":"clarification_required","run_id":"r_clar","seq":2,"payload":{"clarification":"Which revenue column should be analyzed?","candidate_columns":["gross_revenue","net_revenue"],"slot_filling":{"card_type":"target_selector"}}}\n\n',
      'event: run_completed\ndata: {"event_id":"c3","event_type":"run_completed","run_id":"r_clar","status":"needs_clarification","seq":3}\n\n',
      'event: final\ndata: {"type":"final","run_id":"r_clar","status":"NEEDS_CLARIFICATION","decision":"clarify","response":"Which revenue column should be analyzed?"}\n\n',
    ]);

  const seen = [];
  const finalObj = await streamCopilotRun({
    apiBase: 'http://localhost:8000',
    headers: {},
    body: { query: 'analyze revenue' },
    onEvent: (ev) => seen.push(ev.event_type),
  });
  assert.deepEqual(seen, ['run_started', 'clarification_required', 'run_completed', 'final']);
  assert.equal(finalObj.decision, 'clarify');
  assert.equal(finalObj.clarification, 'Which revenue column should be analyzed?');
  assert.deepEqual(finalObj.candidate_columns, ['gross_revenue', 'net_revenue']);
  assert.equal(finalObj.slot_filling.card_type, 'target_selector');

  // Also test final carrying clarification & candidate_columns directly without prior clarification_required
  globalThis.fetch = async () =>
    makeSseResponse([
      'event: run_started\ndata: {"event_id":"c4","event_type":"run_started","run_id":"r_clar2","seq":1}\n\n',
      'event: run_completed\ndata: {"event_id":"c5","event_type":"run_completed","run_id":"r_clar2","seq":2}\n\n',
      'event: final\ndata: {"type":"final","run_id":"r_clar2","status":"NEEDS_CLARIFICATION","decision":"clarify","clarification":"Pick target column.","candidate_columns":["churned","retained"]}\n\n',
    ]);

  const directFinal = await streamCopilotRun({
    apiBase: 'http://localhost:8000',
    headers: {},
    body: { query: 'train churn' },
  });
  globalThis.fetch = origFetch;

  assert.equal(directFinal.decision, 'clarify');
  assert.equal(directFinal.clarification, 'Pick target column.');
  assert.deepEqual(directFinal.candidate_columns, ['churned', 'retained']);
}

// 12. Run canvas preserves backend event order while idempotently updating artifacts.
{
  let state = { ...initialWorkflowState };
  state = workflowReducer(state, {
    type: 'APPEND_ARTIFACT',
    payload: { artifact_id: 'late-fetch', canvas_order: 20, title: 'Second step' },
  });
  state = workflowReducer(state, {
    type: 'APPEND_ARTIFACT',
    payload: { artifact_id: 'early-fetch', canvas_order: 10, title: 'First step' },
  });
  state = workflowReducer(state, {
    type: 'APPEND_ARTIFACT',
    payload: { artifact_id: 'late-fetch', canvas_order: 20, status: 'ready' },
  });
  assert.deepEqual(state.artifacts.map((item) => item.artifact_id), ['early-fetch', 'late-fetch']);
  assert.equal(state.artifacts[1].title, 'Second step');
  assert.equal(state.artifacts[1].status, 'ready');
}

// 13. App rejects late artifact fetches from a superseded stream.
{
  const appSource = fs.readFileSync(new URL('../src/App.jsx', import.meta.url), 'utf8');
  assert.match(appSource, /activeStreamTokenRef/);
  assert.match(appSource, /expectedStreamToken:\s*submissionStreamToken/);
  assert.match(appSource, /if \(isStaleStream\(\)\) return null;/);
  assert.match(appSource, /canvasOrder:\s*ev\.seq/);
}

// 14. Remote Markdown images become click-only links instead of automatic requests.
{
  const formattedSource = fs.readFileSync(new URL('../src/components/copilot/formattedText.jsx', import.meta.url), 'utf8');
  assert.match(formattedSource, /return `\[\$\{alt \|\| 'Remote image'\}\]\(\$\{candidate\}\)`/);
  assert.doesNotMatch(formattedSource, /if \(\/\^\(https\?:\\\/\\\/\|data:image/);
}

console.log('test_run_stream_client: PASS');
