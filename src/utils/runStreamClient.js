/**
 * DataPilot OS — Shared SSE Run Stream Client & Artifact Adapter.
 * Enforces versioned event ordering, idempotent event_id deduplication,
 * terminal-state gating, and explicit stream failure reporting (no silent blocking fallback).
 */

const TERMINAL_EVENTS = new Set(['run_completed', 'run_cancelled', 'run_paused']);

export async function streamCopilotRun({ apiBase, headers, body, signal, onEvent, path = '/api/chat/stream' }) {
  const res = await fetch(`${apiBase}${path}`, {
    method: 'POST',
    headers: { ...headers, 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok || !res.body) {
    const rawErr = await res.json().catch(() => null);
    const errDetail = rawErr?.detail || rawErr?.error || rawErr || {};
    const code = errDetail.code || errDetail.error_code || 'STREAM_CONNECT_FAILED';
    const message = errDetail.message || `Streaming request failed (${res.status})`;
    throw new Error(`[${code}] ${message}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let sseBuf = '';
  const seenEventIds = new Set();
  let terminalReached = false;
  let terminalEvent = null;
  let terminalPayload = null;
  let latestSteps = null;
  const subagentsById = new Map();
  let latestClarification = null;
  let latestFocus = null;
  let thoughtBuffer = '';
  const trackedTools = [];

  const extractClarificationDetails = (src) => {
    if (!src || typeof src !== 'object') return null;
    const p = src.payload && typeof src.payload === 'object' ? src.payload : {};
    const clarText =
      src.clarification ??
      p.clarification ??
      src.message ??
      p.message ??
      src.prompt ??
      p.prompt ??
      null;
    const candCols = Array.isArray(src.candidate_columns)
      ? src.candidate_columns
      : (Array.isArray(src.candidateColumns)
          ? src.candidateColumns
          : (Array.isArray(p.candidate_columns)
              ? p.candidate_columns
              : (Array.isArray(p.candidateColumns) ? p.candidateColumns : [])));
    const slotFilling =
      src.slot_filling ??
      src.slotFilling ??
      p.slot_filling ??
      p.slotFilling ??
      null;
    return {
      clarification: clarText,
      candidate_columns: candCols,
      slot_filling: slotFilling,
      error_code: src.error_code ?? p.error_code ?? null,
    };
  };

  const processBlock = (block) => {
    const lines = block.split(/\r?\n/);
    const dataLines = lines.filter((l) => l.startsWith('data: '));
    if (dataLines.length === 0) return;

    const rawJson = dataLines.map((l) => l.slice(6)).join('\n').trim();
    if (!rawJson) return;

    let ev;
    try {
      ev = JSON.parse(rawJson);
    } catch {
      throw new Error('[INVALID_EVENT_PAYLOAD] Received malformed SSE event JSON from backend.');
    }

    if (!ev || typeof ev !== 'object') {
      throw new Error('[INVALID_EVENT_PAYLOAD] Received non-object SSE event.');
    }

    const evId = ev.event_id;
    if (evId) {
      if (seenEventIds.has(evId)) return; // Idempotent deduplication
      seenEventIds.add(evId);
    }

    const evType = ev.event_type || ev.type || 'message';

    // Reject late/stale non-final events after run reached terminal state
    if (terminalReached && evType !== 'final') {
      return;
    }

    if (evType === 'steps_updated') {
      const rawSteps = Array.isArray(ev.payload?.steps)
        ? ev.payload.steps
        : (Array.isArray(ev.steps) ? ev.steps : null);
      if (rawSteps) {
        latestSteps = rawSteps
          .filter((s) => s && typeof s === 'object')
          .map((s, idx) => ({
            title: String(s.title || s.label || s.step_name || `Step ${idx + 1}`),
            status: String(s.status || 'pending').toLowerCase(),
          }));
      }
    } else if (
      evType === 'subagent_started' ||
      evType === 'subagent_completed' ||
      evType === 'subagent_failed'
    ) {
      const p = ev.payload && typeof ev.payload === 'object' ? ev.payload : {};
      const workerId = ev.worker_id || p.worker_id || ev.id || null;
      const workerRole = ev.role || p.role || workerId || `worker_${subagentsById.size + 1}`;
      const key = workerId || workerRole;
      const prev = subagentsById.get(key) || {};
      const status =
        evType === 'subagent_started'
          ? 'running'
          : (evType === 'subagent_completed' ? 'completed' : 'failed');
      subagentsById.set(key, {
        ...prev,
        worker_id: workerId || key,
        role: workerRole,
        objective: ev.objective || p.objective || prev.objective || '',
        status,
        raw_status: ev.status || p.status || prev.raw_status || null,
        latency_ms: ev.latency_ms ?? p.latency_ms ?? prev.latency_ms ?? null,
        error: ev.error || p.error || prev.error || null,
        error_code: ev.error_code || p.error_code || prev.error_code || null,
      });
    } else if (evType === 'clarification_required') {
      latestClarification = extractClarificationDetails(ev);
    } else if (evType === 'focus_updated') {
      const focusVal =
        ev.focus ??
        ev.payload?.focus ??
        ev.label ??
        ev.payload?.label ??
        ev.message ??
        ev.payload?.message ??
        null;
      if (focusVal !== null && focusVal !== undefined && String(focusVal).trim()) {
        latestFocus = String(focusVal).trim();
      }
    } else if (evType === 'thought_delta') {
      const chunk =
        ev.delta ??
        ev.text ??
        ev.thought ??
        ev.payload?.delta ??
        ev.payload?.text ??
        ev.payload?.thought ??
        '';
      if (chunk) {
        thoughtBuffer += String(chunk);
      }
    } else if (evType === 'thought') {
      const delta = ev.delta ?? ev.payload?.delta ?? '';
      const full =
        ev.thought ??
        ev.text ??
        ev.payload?.thought ??
        ev.payload?.text ??
        '';
      if (delta) {
        thoughtBuffer += String(delta);
      } else if (full) {
        thoughtBuffer = String(full);
      }
    } else if (evType === 'tool_call_started' || evType === 'tool_call') {
      const p = ev.payload && typeof ev.payload === 'object' ? ev.payload : {};
      const tName = ev.tool_id || ev.tool || p.tool_id || p.tool || 'tool';
      const stepId = ev.step_id || p.step_id || null;
      const args = ev.arguments ?? p.arguments ?? ev.args ?? p.args ?? null;
      trackedTools.push({
        id: stepId || ev.id || `${tName}-${trackedTools.length}`,
        tool: tName,
        ok: null,
        arguments: args,
        output: null,
        error: null,
        durationMs: null,
        rowCount: null,
      });
    } else if (evType === 'tool_call_completed' || evType === 'tool_result') {
      const p = ev.payload && typeof ev.payload === 'object' ? ev.payload : ev;
      const tName = ev.tool_id || ev.tool || p.tool_id || p.tool;
      const stepId = ev.step_id || p.step_id || null;
      const ok = p.ok !== undefined ? Boolean(p.ok) : !(p.error || p.error_message || ev.error || ev.error_message);
      const output = p.output ?? p.result ?? p.observation ?? p.summary ?? ev.output ?? ev.result ?? null;
      const error = p.error_message ?? p.error ?? ev.error_message ?? ev.error ?? (!ok ? 'Tool execution failed' : null);
      const target = [...trackedTools].reverse().find((t) =>
        (stepId && t.id === stepId) || (t.tool === tName && t.ok === null)
      );
      if (target) {
        target.ok = ok;
        target.durationMs = p.duration_ms ?? p.latency_ms ?? null;
        target.rowCount = p.row_count ?? null;
        if (target.arguments == null && (p.arguments !== undefined || ev.arguments !== undefined)) {
          target.arguments = p.arguments ?? ev.arguments;
        }
        target.output = output;
        target.error = error;
      } else {
        trackedTools.push({
          id: stepId || ev.id || `${tName || 'tool'}-${trackedTools.length}`,
          tool: tName || 'tool',
          ok,
          arguments: p.arguments ?? ev.arguments ?? null,
          output,
          error,
          durationMs: p.duration_ms ?? p.latency_ms ?? null,
          rowCount: p.row_count ?? null,
        });
      }
    } else if (evType === 'step_failed') {
      const p = ev.payload && typeof ev.payload === 'object' ? ev.payload : {};
      const stepId = ev.step_id || p.step_id || null;
      const tName = ev.tool_id || ev.tool || p.tool_id || p.tool || null;
      const errMsg = p.error_message || p.error || ev.error || 'Step failed';
      const target = [...trackedTools].reverse().find((t) =>
        (stepId && t.id === stepId) || (tName && t.tool === tName && t.ok === null)
      );
      if (target) {
        target.ok = false;
        target.error = errMsg;
        target.durationMs = p.duration_ms ?? p.latency_ms ?? target.durationMs;
        if (target.arguments == null && (p.arguments !== undefined || ev.arguments !== undefined)) {
          target.arguments = p.arguments ?? ev.arguments;
        }
        if (p.output !== undefined || ev.output !== undefined) {
          target.output = p.output ?? ev.output;
        }
      }
    }

    const isRunLevelFailure = evType === 'step_failed' && (!ev.step_id || ev.task_status === 'failed');
    if (TERMINAL_EVENTS.has(evType) || isRunLevelFailure) {
      terminalReached = true;
      terminalEvent = { ...ev, event_type: evType, type: evType };
    }
    if (evType === 'final') {
      terminalReached = true;
      terminalPayload = ev;
    }

    if (typeof onEvent === 'function') {
      const emitted = { ...ev, event_type: evType, type: evType };
      if (evType === 'focus_updated' && latestFocus !== null && emitted.focus === undefined) {
        emitted.focus = latestFocus;
      }
      if ((evType === 'thought_delta' || evType === 'thought') && thoughtBuffer) {
        emitted.accumulated_thought = thoughtBuffer;
      }
      onEvent(emitted);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    sseBuf += decoder.decode(value, { stream: true });
    const blocks = sseBuf.split(/\r?\n\r?\n/);
    sseBuf = blocks.pop() || '';
    for (const block of blocks) {
      if (block.trim()) processBlock(block);
    }
  }
  if (sseBuf.trim()) {
    processBlock(sseBuf);
  }

  if (!terminalPayload && !terminalReached) {
    throw new Error('[STREAM_INTERRUPTED] Execution stream closed before terminal confirmation.');
  }

  const trackedSubagents = subagentsById.size > 0 ? Array.from(subagentsById.values()) : null;
  const finalTools = trackedTools.length > 0 ? trackedTools : null;

  if (terminalPayload) {
    const out = { ...terminalPayload };
    if (latestSteps && !Array.isArray(out.steps)) {
      out.steps = latestSteps;
    }
    if (trackedSubagents && !Array.isArray(out.subagents)) {
      out.subagents = trackedSubagents;
    }
    if (finalTools && !Array.isArray(out.tool_calls)) {
      out.tool_calls = finalTools;
    }
    if (thoughtBuffer && !out.thought && !out.thought_process) {
      out.thought = thoughtBuffer;
    }
    if (latestFocus && !out.focus) {
      out.focus = latestFocus;
    }
    const isClarifyFinal =
      out.decision === 'clarify' ||
      String(out.status || '').toUpperCase() === 'NEEDS_CLARIFICATION';
    if (isClarifyFinal) {
      const extracted = extractClarificationDetails(out) || {};
      const clarText =
        extracted.clarification ??
        latestClarification?.clarification ??
        out.response ??
        out.answer ??
        null;
      const candCols =
        (Array.isArray(extracted.candidate_columns) && extracted.candidate_columns.length > 0
          ? extracted.candidate_columns
          : null) ??
        latestClarification?.candidate_columns ??
        extracted.candidate_columns ??
        [];
      const slotFill = extracted.slot_filling ?? latestClarification?.slot_filling ?? null;

      if (clarText !== null && clarText !== undefined) {
        out.clarification = clarText;
        if (!out.response) {
          out.response = clarText;
        }
      }
      out.candidate_columns = Array.isArray(candCols) ? candCols : [];
      if (slotFill !== null && slotFill !== undefined && out.slot_filling === undefined) {
        out.slot_filling = slotFill;
      }
    }
    return out;
  }

  if (terminalEvent?.event_type === 'run_completed') {
    const p = terminalEvent.payload || {};
    const isClarify =
      p.decision === 'clarify' ||
      String(terminalEvent.status || '').toUpperCase() === 'NEEDS_CLARIFICATION' ||
      Boolean(latestClarification);
    const clarText = p.clarification || latestClarification?.clarification || null;
    const candCols =
      (Array.isArray(p.candidate_columns) && p.candidate_columns) ||
      latestClarification?.candidate_columns ||
      [];
    return {
      type: 'final',
      run_id: terminalEvent.run_id,
      status: isClarify ? 'NEEDS_CLARIFICATION' : String(terminalEvent.status || 'SUCCEEDED').toUpperCase(),
      decision: p.decision || (isClarify ? 'clarify' : 'converse'),
      response: p.response || clarText || '',
      ...(clarText ? { clarification: clarText } : {}),
      ...(isClarify ? { candidate_columns: candCols } : {}),
      ...(latestSteps ? { steps: latestSteps } : {}),
      ...(trackedSubagents ? { subagents: trackedSubagents } : {}),
      ...(finalTools ? { tool_calls: finalTools } : {}),
      ...(thoughtBuffer ? { thought: thoughtBuffer } : {}),
      ...(latestFocus ? { focus: latestFocus } : {}),
      artifact_refs: Array.isArray(p.artifact_refs) ? p.artifact_refs : [],
      undo_available: Boolean(p.undo_available),
      undo_summary: p.undo_summary || null,
    };
  }

  if (terminalEvent?.event_type === 'run_paused') {
    const p = terminalEvent.payload || {};
    const pauseMsg = p.response || p.answer || p.message || 'Execution paused at safe checkpoint.';
    return {
      type: 'final',
      run_id: terminalEvent.run_id,
      status: 'PAUSED',
      decision: 'paused',
      answer: pauseMsg,
      response: pauseMsg,
      checkpoint: p.checkpoint || terminalEvent.checkpoint || null,
      resume_checkpoint: p.resume_checkpoint || terminalEvent.resume_checkpoint || null,
      ...(latestSteps ? { steps: latestSteps } : {}),
      ...(trackedSubagents ? { subagents: trackedSubagents } : {}),
      ...(finalTools ? { tool_calls: finalTools } : {}),
      ...(thoughtBuffer ? { thought: thoughtBuffer } : {}),
      ...(latestFocus ? { focus: latestFocus } : {}),
      artifact_refs: Array.isArray(p.artifact_refs) ? p.artifact_refs : [],
    };
  }

  if (terminalEvent?.event_type === 'run_cancelled') {
    const p = terminalEvent.payload || {};
    return {
      type: 'final',
      run_id: terminalEvent.run_id,
      status: 'CANCELLED',
      decision: 'cancelled',
      response: p.response || p.message || 'Execution cancelled by user.',
      ...(latestSteps ? { steps: latestSteps } : {}),
      ...(trackedSubagents ? { subagents: trackedSubagents } : {}),
      ...(finalTools ? { tool_calls: finalTools } : {}),
      ...(thoughtBuffer ? { thought: thoughtBuffer } : {}),
      ...(latestFocus ? { focus: latestFocus } : {}),
      artifact_refs: Array.isArray(p.artifact_refs) ? p.artifact_refs : [],
    };
  }

  if (terminalEvent?.event_type === 'step_failed') {
    const p = terminalEvent.payload || {};
    return {
      type: 'final',
      run_id: terminalEvent.run_id,
      status: 'FAILED',
      decision: 'error',
      response: p.error_message || p.error || 'Execution failed.',
      error_code: p.error_code || null,
      ...(latestSteps ? { steps: latestSteps } : {}),
      ...(trackedSubagents ? { subagents: trackedSubagents } : {}),
      ...(finalTools ? { tool_calls: finalTools } : {}),
      ...(thoughtBuffer ? { thought: thoughtBuffer } : {}),
      ...(latestFocus ? { focus: latestFocus } : {}),
      artifact_refs: Array.isArray(p.artifact_refs) ? p.artifact_refs : [],
    };
  }

  return {
    status: 'SUCCEEDED',
    decision: 'converse',
    response: '',
    ...(latestSteps ? { steps: latestSteps } : {}),
    ...(trackedSubagents ? { subagents: trackedSubagents } : {}),
    ...(finalTools ? { tool_calls: finalTools } : {}),
    ...(thoughtBuffer ? { thought: thoughtBuffer } : {}),
    ...(latestFocus ? { focus: latestFocus } : {}),
  };
}

const KNOWN_SUPPORTED_ARTIFACT_TYPES = new Set([
  'operator_result',
  'sql_result',
  'table',
  'code',
  'plot',
  'chart',
  'echarts_option',
  'report',
  'receipt',
  'diff',
  'file',
  'file_download',
  'document_preview',
  'document',
  'web_search',
  'web_page',
  'command_output',
  'python_result',
  'system_info',
  'reconciliation_report',
  'html_sandbox',
  'mcp_app',
  'metrics',
]);

export function artifactDocToPresentation(artifactDoc) {
  if (!artifactDoc || typeof artifactDoc !== 'object') return null;
  const content = artifactDoc.content && typeof artifactDoc.content === 'object' ? artifactDoc.content : {};
  const artType = String(artifactDoc.artifact_type || content.type || 'result').toLowerCase();

  const tableRows = Array.isArray(content.table)
    ? content.table
    : (Array.isArray(content.table?.rows)
        ? content.table.rows
        : (Array.isArray(content.data?.records)
            ? content.data.records
            : (Array.isArray(content.data?.rows) ? content.data.rows : [])));
  const tableCols = Array.isArray(content.columns) && content.columns.length > 0
    ? content.columns
    : (Array.isArray(content.table?.columns) && content.table.columns.length > 0
        ? content.table.columns
        : (Array.isArray(content.data?.columns) && content.data.columns.length > 0
            ? content.data.columns
            : (tableRows.length > 0 && typeof tableRows[0] === 'object' && tableRows[0] !== null
                ? Object.keys(tableRows[0])
                : [])));

  const executedSql =
    (typeof content.executed_sql === 'string' && content.executed_sql) ||
    (typeof content.sql === 'string' && content.sql) ||
    (typeof content.data?.executed_sql === 'string' && content.data.executed_sql) ||
    (typeof content.data?.sql === 'string' && content.data.sql) ||
    null;
  const codeText = content.reproducible_code || content.code || executedSql || null;
  const plotImg = content.chart?.image_base64 || content.plot_base64 || content.plot_image || null;
  const plotlySpec = content.plotly_spec || content.chart?.plotly_spec || null;
  const echartsOption = content.echarts_option || content.chart?.echarts_option || null;
  const htmlSandbox =
    content.html_sandbox ||
    content.mcp_app ||
    (typeof content.html === 'string' ? { html: content.html, title: artifactDoc.title } : null);
  const diffPayload =
    typeof content.diff === 'string' || (content.diff && typeof content.diff === 'object')
      ? content.diff
      : (typeof content.patch === 'string' ? content.patch : null);
  const commandOutput = content.command_output && typeof content.command_output === 'object' ? content.command_output : null;
  const pythonResult = content.python_result && typeof content.python_result === 'object' ? content.python_result : null;
  const documentPreview = content.document_preview && typeof content.document_preview === 'object' ? content.document_preview : null;
  const webSearch = content.web_search && typeof content.web_search === 'object' ? content.web_search : null;
  const webPage = content.web_page && typeof content.web_page === 'object' ? content.web_page : null;
  const systemInfo = content.system_info && typeof content.system_info === 'object' ? content.system_info : null;
  const reconciliationReport = content.reconciliation_report && typeof content.reconciliation_report === 'object'
    ? content.reconciliation_report
    : null;

  const metrics = (content.metrics && typeof content.metrics === 'object' && !Array.isArray(content.metrics))
    ? content.metrics
    : (content.data && typeof content.data === 'object' && !Array.isArray(content.data) ? content.data : {});
  const extendedMetrics =
    (content.extended_metrics && typeof content.extended_metrics === 'object' ? content.extended_metrics : null) ||
    (content.data?.extended_metrics && typeof content.data.extended_metrics === 'object' ? content.data.extended_metrics : null);
  const cvFolds = Array.isArray(content.cv_folds)
    ? content.cv_folds
    : (Array.isArray(content.data?.cv_folds) ? content.data.cv_folds : []);
  const residualDiagnostics =
    (content.residual_diagnostics && typeof content.residual_diagnostics === 'object' ? content.residual_diagnostics : null) ||
    (content.data?.residual_diagnostics && typeof content.data.residual_diagnostics === 'object' ? content.data.residual_diagnostics : null);
  const thresholdTuningPayload =
    (content.threshold_tuning_payload && typeof content.threshold_tuning_payload === 'object' ? content.threshold_tuning_payload : null) ||
    (content.data?.threshold_tuning_payload && typeof content.data.threshold_tuning_payload === 'object' ? content.data.threshold_tuning_payload : null);
  const explainPlan = content.explain_plan || content.data?.explain_plan || null;
  const manifest = content.manifest && typeof content.manifest === 'object' ? content.manifest : null;

  const report = content.report && typeof content.report === 'object' ? content.report : null;
  const reportUrl = typeof content.report_url === 'string' ? content.report_url : null;
  const receiptId = typeof content.receipt_id === 'string' ? content.receipt_id : null;
  const downloadUrl =
    (typeof content.download_url === 'string' && content.download_url) ||
    (typeof artifactDoc.download_url === 'string' && artifactDoc.download_url) ||
    (typeof content.file?.download_url === 'string' && content.file.download_url) ||
    null;

  const displayBundle = Array.isArray(content.display_bundle)
    ? content.display_bundle
    : (Array.isArray(artifactDoc.display_bundle) ? artifactDoc.display_bundle : []);

  const isUnknownBlob = artType === 'unknown_blob';
  const hasStructuredPayload =
    tableRows.length > 0 ||
    tableCols.length > 0 ||
    Boolean(codeText) ||
    Boolean(plotImg) ||
    Boolean(plotlySpec) ||
    Boolean(echartsOption) ||
    Boolean(htmlSandbox) ||
    Boolean(diffPayload) ||
    Boolean(commandOutput) ||
    Boolean(pythonResult) ||
    Boolean(documentPreview) ||
    Boolean(webSearch) ||
    Boolean(webPage) ||
    Boolean(systemInfo) ||
    Boolean(reconciliationReport) ||
    Boolean(extendedMetrics) ||
    cvFolds.length > 0 ||
    Boolean(residualDiagnostics) ||
    Boolean(thresholdTuningPayload) ||
    Boolean(explainPlan) ||
    Boolean(manifest) ||
    Boolean(downloadUrl) ||
    Boolean(report) ||
    Boolean(receiptId) ||
    displayBundle.length > 0;

  const isSupported = !isUnknownBlob && (hasStructuredPayload || KNOWN_SUPPORTED_ARTIFACT_TYPES.has(artType));

  return {
    artifact_id: artifactDoc.artifact_id,
    run_id: artifactDoc.run_id,
    artifact_type: artType,
    title: artifactDoc.title || 'Analysis Artifact',
    status: artifactDoc.status || 'created',
    unsupported: !isSupported,
    output_tables: (tableRows.length > 0 || tableCols.length > 0)
      ? [{
          name: artifactDoc.title || 'Result Table',
          columns: tableCols,
          rows: tableRows,
          row_count: content.row_count ?? tableRows.length,
        }]
      : [],
    plot_image: plotImg,
    plotly_spec: plotlySpec,
    echarts_option: echartsOption,
    html_sandbox: htmlSandbox,
    diff: diffPayload,
    command_output: commandOutput,
    python_result: pythonResult,
    document_preview: documentPreview,
    web_search: webSearch,
    web_page: webPage,
    system_info: systemInfo,
    reconciliation_report: reconciliationReport,
    reproducible_code: codeText,
    executed_sql: executedSql,
    explain_plan: explainPlan,
    manifest,
    metrics,
    extended_metrics: extendedMetrics,
    cv_folds: cvFolds,
    residual_diagnostics: residualDiagnostics,
    threshold_tuning_payload: thresholdTuningPayload,
    report,
    report_url: reportUrl,
    receipt_id: receiptId,
    download_url: downloadUrl,
    display_bundle: displayBundle,
    summary: content.summary || artifactDoc.title || '',
    raw_content: content,
  };
}
