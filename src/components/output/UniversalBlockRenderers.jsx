import React, { useMemo, useState } from 'react';
import {
  FileText,
  FileSpreadsheet,
  Download,
  Copy,
  Check,
  ChevronRight,
  ChevronDown,
  ChevronLeft,
  Globe,
  Terminal,
  Cpu,
  GitCompare,
  ShieldCheck,
  AlertTriangle,
  Maximize2,
  ExternalLink,
  Table as TableIcon,
  Code,
  Braces,
  Activity,
} from 'lucide-react';
import { API, getAuthHeaders } from '../../apiConfig';
import InteractiveChart from '../InteractiveChart';
import { createFormattedTextRenderer } from '../copilot/formattedText';
import EChartsCanvas from './EChartsCanvas';
import SandboxedHtmlWidget from './SandboxedHtmlWidget';
import NativeArtifactActions from './NativeArtifactActions';

const MAX_BROWSER_ARTIFACT_BYTES = 100 * 1024 * 1024;

const DEFAULT_PRIORITY_BY_KIND = {
  mcp_app: 48,
  html_sandbox: 45,
  echarts: 100,
  plotly: 88,
  plot: 86,
  chart: 86,
  png: 82,
  diff: 80,
  document: 78,
  document_preview: 78,
  file: 75,
  file_download: 75,
  metrics: 72,
  ml_metrics: 72,
  grid: 68,
  table: 68,
  web: 65,
  web_search: 65,
  web_page: 65,
  command_output: 60,
  python_result: 60,
  system_info: 58,
  reconciliation_report: 58,
  code: 50,
  sql: 50,
  markdown: 55,
  json: 10,
};

function formatBytes(bytes) {
  const num = Number(bytes);
  if (!Number.isFinite(num) || num < 0) return null;
  if (num < 1024) return `${num} B`;
  if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
  if (num < 1024 * 1024 * 1024) return `${(num / (1024 * 1024)).toFixed(2)} MB`;
  return `${(num / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatCellValue(val) {
  if (val === null || val === undefined) return '—';
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) return String(val);
    return Number.isInteger(val) ? val.toLocaleString() : Number(val.toFixed(4)).toString();
  }
  if (typeof val === 'boolean') return val ? 'true' : 'false';
  if (typeof val === 'object') {
    try {
      return JSON.stringify(val);
    } catch {
      return String(val);
    }
  }
  return String(val);
}

function isSafeHttpUrl(rawUrl) {
  if (typeof rawUrl !== 'string') return false;
  return /^https?:\/\/.+/i.test(rawUrl.trim());
}

function resolveApiUrl(apiBase, rawPath) {
  if (!rawPath || typeof rawPath !== 'string') return '';
  const trimmed = rawPath.trim();
  const base = String(apiBase || API || '').replace(/\/+$/, '');
  try {
    const target = new URL(trimmed, `${base}/`);
    const allowedBase = new URL(`${base}/`);
    if (target.origin !== allowedBase.origin) return '';
    if (target.pathname !== '/api/chat/download-artifact-file') return '';
    return target.toString();
  } catch {
    return '';
  }
}

function basenameOf(rawPath) {
  if (!rawPath || typeof rawPath !== 'string') return '';
  const parts = rawPath.split(/[/\\]/);
  return parts[parts.length - 1] || rawPath;
}

function safeDownloadFilename(rawName) {
  const clean = basenameOf(String(rawName || ''))
    .split('')
    .filter((char) => {
      const code = char.charCodeAt(0);
      return code >= 32 && code !== 127;
    })
    .join('')
    .trim();
  return clean || 'artifact-download';
}

// ---------------------------------------------------------------------------
// 1. DiffBlockRenderer
// ---------------------------------------------------------------------------
export function DiffBlockRenderer({ diff, title = 'Patch Diff', compact = false }) {
  const [copied, setCopied] = useState(false);

  const { patchText, filePath, lines, additions, deletions } = useMemo(() => {
    const rawPatch =
      typeof diff === 'string'
        ? diff
        : (diff?.patch || diff?.diff || diff?.content || '');
    const text = typeof rawPatch === 'string' ? rawPatch : JSON.stringify(rawPatch, null, 2);
    const splitLines = text ? text.split(/\r?\n/) : [];
    let add = 0;
    let del = 0;
    let detectedPath = typeof diff === 'object' && diff ? (diff.file_path || diff.path || '') : '';

    for (const ln of splitLines) {
      if (ln.startsWith('+++ ') && !detectedPath) {
        detectedPath = ln.slice(4).replace(/^b\//, '').trim();
      } else if (ln.startsWith('+') && !ln.startsWith('+++')) {
        add += 1;
      } else if (ln.startsWith('-') && !ln.startsWith('---')) {
        del += 1;
      }
    }
    return {
      patchText: text,
      filePath: detectedPath,
      lines: splitLines,
      additions: typeof diff === 'object' && diff?.additions !== undefined ? diff.additions : add,
      deletions: typeof diff === 'object' && diff?.deletions !== undefined ? diff.deletions : del,
    };
  }, [diff]);
  const visibleLineLimit = compact ? 400 : 2000;
  const visibleLines = lines.slice(0, visibleLineLimit);

  const handleCopy = async () => {
    if (!patchText) return;
    try {
      await navigator.clipboard?.writeText(patchText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  if (!patchText) {
    return (
      <div style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, color: '#64748b', fontSize: 12 }}>
        No diff payload available.
      </div>
    );
  }

  return (
    <div
      data-testid="diff-block-renderer"
      style={{
        background: '#0c101d',
        border: '1px solid #1e293b',
        borderRadius: 8,
        overflow: 'hidden',
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          padding: '8px 12px',
          background: '#0f172a',
          borderBottom: '1px solid #1e293b',
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
          <GitCompare size={13} color="#38bdf8" />
          <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>
            {filePath || title}
          </span>
          <span style={{ fontSize: 10, fontWeight: 700, color: '#4ade80', background: 'rgba(16, 185, 129, 0.14)', borderRadius: 4, padding: '1px 6px' }}>
            +{additions}
          </span>
          <span style={{ fontSize: 10, fontWeight: 700, color: '#f87171', background: 'rgba(239, 68, 68, 0.14)', borderRadius: 4, padding: '1px 6px' }}>
            -{deletions}
          </span>
        </div>

        <button
          type="button"
          onClick={handleCopy}
          style={{
            background: '#1e293b',
            color: '#e2e8f0',
            border: '1px solid #334155',
            borderRadius: 4,
            padding: '3px 8px',
            fontSize: 10,
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            gap: 4,
          }}
        >
          {copied ? <Check size={11} color="#4ade80" /> : <Copy size={11} />}
          {copied ? 'Copied' : 'Copy Patch'}
        </button>
      </div>

      <div
        style={{
          maxHeight: compact ? 220 : 440,
          overflow: 'auto',
          fontFamily: 'var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace)',
          fontSize: 11,
          lineHeight: 1.5,
          background: '#090d16',
        }}
      >
        {visibleLines.map((line, idx) => {
          let bg = 'transparent';
          let fg = '#cbd5e1';
          if (line.startsWith('@@')) {
            bg = 'rgba(99, 102, 241, 0.14)';
            fg = '#a5b4fc';
          } else if (line.startsWith('---') || line.startsWith('+++')) {
            bg = 'rgba(56, 189, 248, 0.08)';
            fg = '#7dd3fc';
          } else if (line.startsWith('+')) {
            bg = 'rgba(16, 185, 129, 0.13)';
            fg = '#86efac';
          } else if (line.startsWith('-')) {
            bg = 'rgba(239, 68, 68, 0.13)';
            fg = '#fca5a5';
          }
          return (
            <div
              key={idx}
              style={{
                display: 'flex',
                gap: 10,
                padding: '1px 10px',
                background: bg,
                color: fg,
                whiteSpace: 'pre',
              }}
            >
              <span style={{ color: '#475569', userSelect: 'none', minWidth: 28, textAlign: 'right' }}>
                {idx + 1}
              </span>
              <span>{line || ' '}</span>
            </div>
          );
        })}
        {lines.length > visibleLines.length && (
          <div style={{ padding: '6px 10px', color: '#fbbf24', background: 'rgba(245, 158, 11, 0.08)' }}>
            Showing {visibleLines.length.toLocaleString()} of {lines.length.toLocaleString()} diff lines. Copy Patch keeps the complete diff.
          </div>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// 2. FileDownloadCardRenderer
// ---------------------------------------------------------------------------
export function FileDownloadCardRenderer({
  file,
  title,
  apiBase,
  authHeaders,
  onOpenReceipt,
  compact = false,
}) {
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState(null);
  const [copiedSha, setCopiedSha] = useState(false);

  const info = useMemo(() => {
    const src = file && typeof file === 'object' ? file : {};
    const path = src.path || src.file_path || src.output_path || '';
    const filename = src.filename || src.name || src.file_name || basenameOf(path) || title || 'exported-artifact';
    const ext = (src.format || (filename.includes('.') ? filename.split('.').pop() : '') || 'file').toUpperCase();
    const sizeLabel = formatBytes(src.size_bytes ?? src.size);
    const sha256 = typeof src.sha256 === 'string' ? src.sha256 : '';
    const downloadUrl =
      src.download_url ||
      src.url ||
      (path ? `/api/chat/download-artifact-file?path=${encodeURIComponent(path)}` : '');
    return {
      filename,
      path,
      ext,
      sizeLabel,
      sha256,
      downloadUrl,
      receiptId: src.receipt_id || null,
      rowCount: src.row_count ?? null,
      columnCount: src.column_count ?? null,
      sizeBytes: Number.isFinite(Number(src.size_bytes ?? src.size)) ? Number(src.size_bytes ?? src.size) : null,
      hasNativeAccess: Boolean(src.file_token || src.native_actions || src.native_grants),
    };
  }, [file, title]);

  const handleDownload = async () => {
    if (!info.downloadUrl || downloading) return;
    setDownloading(true);
    setDownloadError(null);
    try {
      if (info.sizeBytes !== null && info.sizeBytes > MAX_BROWSER_ARTIFACT_BYTES) {
        throw new Error('Large artifacts must use Save copy to avoid loading them into browser memory.');
      }
      const targetUrl = resolveApiUrl(apiBase, info.downloadUrl);
      if (!targetUrl) {
        throw new Error('Blocked unsafe artifact download URL.');
      }
      const resolvedHeaders =
        typeof authHeaders === 'function'
          ? authHeaders()
          : (authHeaders && typeof authHeaders === 'object' && Object.keys(authHeaders).length > 0
              ? authHeaders
              : getAuthHeaders());

      const res = await fetch(targetUrl, {
        headers: resolvedHeaders,
        credentials: 'omit',
        redirect: 'error',
      });
      if (!res.ok) {
        let msg = `Download failed (${res.status})`;
        try {
          const errJson = await res.json();
          msg = errJson?.detail?.message || errJson?.detail || errJson?.error || msg;
        } catch {
          const txt = await res.text().catch(() => '');
          if (txt) msg = txt.slice(0, 200);
        }
        throw new Error(msg);
      }

      const contentLength = Number(res.headers?.get?.('Content-Length'));
      if (Number.isFinite(contentLength) && contentLength > MAX_BROWSER_ARTIFACT_BYTES) {
        throw new Error('Large artifacts must use Save copy to avoid loading them into browser memory.');
      }

      const blob = await res.blob();
      if (blob.size > MAX_BROWSER_ARTIFACT_BYTES) {
        throw new Error('Artifact exceeded the browser download safety limit.');
      }
      const disp = res.headers?.get?.('Content-Disposition') || '';
      const dispMatch = disp.match(/filename\*?=(?:UTF-8'')?["']?([^"';\n]+)["']?/i);
      const headerFilename = dispMatch?.[1] ? decodeURIComponent(dispMatch[1]) : info.filename;
      const resolvedFilename = safeDownloadFilename(headerFilename);

      const blobUrl = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = blobUrl;
      anchor.download = resolvedFilename;
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      setTimeout(() => URL.revokeObjectURL(blobUrl), 1500);
    } catch (err) {
      setDownloadError(err?.message || 'Unable to download artifact file.');
    } finally {
      setDownloading(false);
    }
  };

  const handleCopySha = async () => {
    if (!info.sha256) return;
    try {
      await navigator.clipboard?.writeText(info.sha256);
      setCopiedSha(true);
      setTimeout(() => setCopiedSha(false), 1600);
    } catch {
      setCopiedSha(false);
    }
  };

  return (
    <div
      data-testid="file-download-card"
      style={{
        background: '#0c101d',
        border: '1px solid #1e293b',
        borderRadius: 8,
        padding: compact ? 10 : 12,
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0, flex: 1 }}>
          <FileText size={16} color="#38bdf8" style={{ flexShrink: 0 }} />
          <div style={{ minWidth: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {info.filename}
              </span>
              <span style={{ fontSize: 10, fontWeight: 700, color: '#7dd3fc', background: 'rgba(56, 189, 248, 0.14)', borderRadius: 4, padding: '1px 6px' }}>
                {info.ext}
              </span>
              {info.sizeLabel && (
                <span style={{ fontSize: 10, color: '#94a3b8' }}>{info.sizeLabel}</span>
              )}
              {info.rowCount !== null && (
                <span style={{ fontSize: 10, color: '#94a3b8' }}>
                  {Number(info.rowCount).toLocaleString()} rows{info.columnCount !== null ? ` × ${info.columnCount} cols` : ''}
                </span>
              )}
            </div>
            {info.path && (
              <div style={{ fontSize: 10, color: '#64748b', fontFamily: 'monospace', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {info.path}
              </div>
            )}
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
          {info.receiptId && typeof onOpenReceipt === 'function' && (
            <button
              type="button"
              onClick={() => onOpenReceipt(info.receiptId)}
              style={{
                background: '#1e293b',
                color: '#a7f3d0',
                border: '1px solid #334155',
                borderRadius: 4,
                padding: '4px 8px',
                fontSize: 10,
                fontWeight: 600,
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: 4,
              }}
            >
              <ShieldCheck size={11} /> Receipt
            </button>
          )}

          {info.downloadUrl && (info.sizeBytes === null || info.sizeBytes <= MAX_BROWSER_ARTIFACT_BYTES) && (
            <button
              type="button"
              onClick={handleDownload}
              disabled={downloading}
              style={{
                background: '#0284c7',
                color: '#ffffff',
                border: '1px solid #38bdf8',
                borderRadius: 4,
                padding: '4px 10px',
                fontSize: 11,
                fontWeight: 600,
                cursor: downloading ? 'wait' : 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: 5,
                opacity: downloading ? 0.7 : 1,
              }}
            >
              <Download size={12} />
              {downloading ? 'Downloading...' : 'Download'}
            </button>
          )}
          {info.hasNativeAccess && (
            <NativeArtifactActions file={file} filename={info.filename} compact={compact} />
          )}
        </div>
      </div>

      {info.sha256 && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 10, color: '#94a3b8', fontFamily: 'monospace' }}>
          <span>SHA-256: {info.sha256.slice(0, 16)}…{info.sha256.slice(-8)}</span>
          <button
            type="button"
            onClick={handleCopySha}
            style={{ background: 'transparent', border: 'none', color: '#38bdf8', cursor: 'pointer', padding: 0, display: 'inline-flex', alignItems: 'center', gap: 3, fontSize: 10 }}
          >
            {copiedSha ? <Check size={10} color="#4ade80" /> : <Copy size={10} />}
            {copiedSha ? 'Copied' : 'Copy'}
          </button>
        </div>
      )}

      {downloadError && (
        <div
          role="alert"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            padding: '6px 10px',
            background: 'rgba(239, 68, 68, 0.14)',
            border: '1px solid rgba(239, 68, 68, 0.35)',
            borderRadius: 4,
            color: '#fca5a5',
            fontSize: 11,
          }}
        >
          <AlertTriangle size={12} />
          <span>{downloadError}</span>
        </div>
      )}
      {info.sizeBytes !== null && info.sizeBytes > MAX_BROWSER_ARTIFACT_BYTES && !info.hasNativeAccess && (
        <div role="alert" style={{ color: '#fbbf24', fontSize: 10 }}>
          This large artifact needs the desktop Save copy action.
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Shared Compact Data Table Helper
// ---------------------------------------------------------------------------
function CompactPreviewTable({ columns, rows, maxRows = 25, maxColumns = 100, maxHeight = 280 }) {
  const safeRows = useMemo(
    () => (Array.isArray(rows) ? rows.slice(0, maxRows) : []),
    [rows, maxRows]
  );
  const safeCols = useMemo(() => {
    if (Array.isArray(columns) && columns.length > 0) return columns.slice(0, maxColumns).map(String);
    if (safeRows.length > 0 && typeof safeRows[0] === 'object' && safeRows[0] !== null) {
      return Object.keys(safeRows[0]).slice(0, maxColumns);
    }
    return [];
  }, [columns, safeRows, maxColumns]);

  if (safeCols.length === 0) {
    return (
      <div style={{ padding: 12, color: '#64748b', fontSize: 11 }}>
        No tabular rows available.
      </div>
    );
  }

  return (
    <div style={{ overflow: 'auto', maxHeight, border: '1px solid #1e293b', borderRadius: 6, background: '#090d16' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
        <thead>
          <tr>
            {safeCols.map((col) => (
              <th
                key={col}
                style={{
                  position: 'sticky',
                  top: 0,
                  background: '#0f172a',
                  color: '#7dd3fc',
                  fontWeight: 700,
                  textAlign: 'left',
                  padding: '6px 8px',
                  borderBottom: '1px solid #1e293b',
                  whiteSpace: 'nowrap',
                }}
              >
                {col}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {safeRows.map((row, rIdx) => (
            <tr key={rIdx} style={{ borderBottom: '1px solid rgba(30, 41, 59, 0.6)' }}>
              {safeCols.map((col) => {
                const cell = Array.isArray(row) ? row[safeCols.indexOf(col)] : row?.[col];
                return (
                  <td
                    key={col}
                    style={{
                      padding: '5px 8px',
                      color: '#e2e8f0',
                      whiteSpace: 'nowrap',
                      maxWidth: 260,
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                    }}
                    title={formatCellValue(cell)}
                  >
                    {formatCellValue(cell)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function MarkdownBlockRenderer({ value, title = 'Markdown' }) {
  const renderFormattedText = useMemo(() => createFormattedTextRenderer(), []);
  const text = typeof value === 'string'
    ? value
    : String(value?.markdown ?? value?.text ?? value?.content ?? '');
  return (
    <div
      data-testid="markdown-block-renderer"
      style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, color: '#e2e8f0', fontSize: 12 }}
    >
      <div style={{ color: '#7dd3fc', fontSize: 11, fontWeight: 700, marginBottom: 8 }}>{title}</div>
      {text ? renderFormattedText(text) : <span style={{ color: '#64748b' }}>No markdown content available.</span>}
    </div>
  );
}

// ---------------------------------------------------------------------------
// 3. DocumentPreviewRenderer (.xlsx, .pdf, .parquet)
// ---------------------------------------------------------------------------
export function DocumentPreviewRenderer({ doc, title, compact = false }) {
  const fmt = String(doc?.format || '').toLowerCase();
  const sheets = Array.isArray(doc?.sheets) ? doc.sheets : [];
  const [selectedSheet, setSelectedSheet] = useState(doc?.active_sheet || sheets[0] || '');
  const [pageIdx, setPageIdx] = useState(0);
  const [copiedPage, setCopiedPage] = useState(false);

  if (!doc || typeof doc !== 'object') {
    return (
      <div style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, color: '#64748b', fontSize: 12 }}>
        No document preview available.
      </div>
    );
  }

  const fileTitle = title || basenameOf(doc.path) || `${fmt.toUpperCase() || 'Document'} Preview`;

  // PDF viewer
  if (fmt === 'pdf') {
    const pages = Array.isArray(doc.pages) ? doc.pages : [];
    const safeIdx = Math.max(0, Math.min(pageIdx, Math.max(0, pages.length - 1)));
    const activePage = pages[safeIdx];

    const handleCopyPage = async () => {
      if (!activePage?.text) return;
      try {
        await navigator.clipboard?.writeText(activePage.text);
        setCopiedPage(true);
        setTimeout(() => setCopiedPage(false), 1600);
      } catch {
        setCopiedPage(false);
      }
    };

    return (
      <div
        data-testid="document-preview-pdf"
        style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <FileText size={14} color="#38bdf8" />
            <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>{fileTitle}</span>
            <span style={{ fontSize: 10, color: '#94a3b8' }}>
              {doc.total_pages ?? pages.length} total pages
            </span>
          </div>

          {pages.length > 0 && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <button
                type="button"
                disabled={safeIdx === 0}
                onClick={() => setPageIdx((i) => Math.max(0, i - 1))}
                style={{ background: '#1e293b', border: '1px solid #334155', color: '#e2e8f0', borderRadius: 4, padding: '2px 6px', fontSize: 10, cursor: safeIdx === 0 ? 'not-allowed' : 'pointer', opacity: safeIdx === 0 ? 0.45 : 1, display: 'flex', alignItems: 'center' }}
              >
                <ChevronLeft size={12} /> Prev
              </button>
              <span style={{ fontSize: 11, color: '#7dd3fc', fontWeight: 600 }}>
                Page {activePage?.page ?? safeIdx + 1} / {pages.length}
              </span>
              <button
                type="button"
                disabled={safeIdx >= pages.length - 1}
                onClick={() => setPageIdx((i) => Math.min(pages.length - 1, i + 1))}
                style={{ background: '#1e293b', border: '1px solid #334155', color: '#e2e8f0', borderRadius: 4, padding: '2px 6px', fontSize: 10, cursor: safeIdx >= pages.length - 1 ? 'not-allowed' : 'pointer', opacity: safeIdx >= pages.length - 1 ? 0.45 : 1, display: 'flex', alignItems: 'center' }}
              >
                Next <ChevronRight size={12} />
              </button>
              <button
                type="button"
                onClick={handleCopyPage}
                style={{ background: '#1e293b', border: '1px solid #334155', color: '#e2e8f0', borderRadius: 4, padding: '2px 8px', fontSize: 10, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4 }}
              >
                {copiedPage ? <Check size={10} color="#4ade80" /> : <Copy size={10} />}
                {copiedPage ? 'Copied' : 'Copy'}
              </button>
            </div>
          )}
        </div>

        {activePage ? (
          <pre
            style={{
              margin: 0,
              padding: 10,
              background: '#090d16',
              border: '1px solid #1e293b',
              borderRadius: 6,
              color: '#e2e8f0',
              fontSize: 11,
              lineHeight: 1.55,
              whiteSpace: 'pre-wrap',
              wordBreak: 'break-word',
              maxHeight: compact ? 200 : 360,
              overflow: 'auto',
            }}
          >
            {activePage.text}
          </pre>
        ) : (
          <div style={{ color: '#64748b', fontSize: 11, padding: 10 }}>
            No extractable text found in PDF pages.
          </div>
        )}
      </div>
    );
  }

  // Excel (.xlsx / .xls) or Parquet
  const activeSheetName = selectedSheet || doc.active_sheet || sheets[0] || '';
  const sheetPreview = doc.sheet_previews?.[activeSheetName];
  const isLoadedSheet = Boolean(sheetPreview) || !doc.active_sheet || activeSheetName === doc.active_sheet;
  const cols = sheetPreview?.columns || (isLoadedSheet ? doc.columns : []);
  const rows = sheetPreview?.sample_rows || (isLoadedSheet ? doc.sample_rows : []);
  const rowCount = sheetPreview?.row_count ?? doc.row_count;
  const colCount = sheetPreview?.column_count ?? doc.column_count;

  return (
    <div
      data-testid={`document-preview-${fmt || 'table'}`}
      style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <FileSpreadsheet size={14} color="#10b981" />
          <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>{fileTitle}</span>
          <span style={{ fontSize: 10, fontWeight: 700, color: '#6ee7b7', background: 'rgba(16, 185, 129, 0.14)', borderRadius: 4, padding: '1px 6px' }}>
            {(fmt || 'DOC').toUpperCase()}
          </span>
        </div>
        {(rowCount !== undefined || colCount !== undefined) && (
          <span style={{ fontSize: 10, color: '#94a3b8' }}>
            {rowCount !== undefined ? `${Number(rowCount).toLocaleString()} rows` : ''}
            {rowCount !== undefined && colCount !== undefined ? ' · ' : ''}
            {colCount !== undefined ? `${colCount} columns` : ''}
          </span>
        )}
      </div>

      {sheets.length > 0 && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          {sheets.map((s) => {
            const active = s === activeSheetName;
            return (
              <button
                key={s}
                type="button"
                onClick={() => setSelectedSheet(s)}
                style={{
                  background: active ? '#1e293b' : '#090d16',
                  color: active ? '#38bdf8' : '#94a3b8',
                  border: active ? '1px solid #38bdf8' : '1px solid #1e293b',
                  borderRadius: 4,
                  padding: '3px 9px',
                  fontSize: 11,
                  fontWeight: active ? 700 : 500,
                  cursor: 'pointer',
                }}
              >
                {s}
              </button>
            );
          })}
        </div>
      )}

      {Array.isArray(doc.schema) && doc.schema.length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {doc.schema.map((colInfo, idx) => (
            <span
              key={colInfo.name || idx}
              style={{
                fontSize: 10,
                background: '#0f172a',
                border: '1px solid #1e293b',
                borderRadius: 4,
                padding: '2px 6px',
                color: '#cbd5e1',
              }}
            >
              <strong>{colInfo.name || colInfo.column}</strong>
              {colInfo.dtype || colInfo.type ? `: ${colInfo.dtype || colInfo.type}` : ''}
            </span>
          ))}
        </div>
      )}

      {isLoadedSheet ? (
        <CompactPreviewTable columns={cols} rows={rows} maxRows={compact ? 10 : 30} maxHeight={compact ? 200 : 340} />
      ) : (
        <div style={{ padding: 12, background: '#090d16', border: '1px solid #1e293b', borderRadius: 6, color: '#94a3b8', fontSize: 11 }}>
          Sheet <strong>{activeSheetName}</strong> is present in this workbook. Only <strong>{doc.active_sheet}</strong> rows were extracted in this step.
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// 4. WebCitationRenderer (web_search & web_page)
// ---------------------------------------------------------------------------
export function WebCitationRenderer({ webSearch, webPage, title, compact = false }) {
  const [copiedUrl, setCopiedUrl] = useState(null);

  const handleCopyUrl = async (url) => {
    if (!url) return;
    try {
      await navigator.clipboard?.writeText(url);
      setCopiedUrl(url);
      setTimeout(() => setCopiedUrl(null), 1500);
    } catch {
      setCopiedUrl(null);
    }
  };

  if (webSearch && typeof webSearch === 'object') {
    const results = Array.isArray(webSearch.results) ? webSearch.results : [];
    const shown = compact ? results.slice(0, 4) : results;
    return (
      <div
        data-testid="web-search-renderer"
        style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Globe size={14} color="#38bdf8" />
            <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>
              {title || 'Web Search Sources'}
            </span>
            {webSearch.query_sent && (
              <span style={{ fontSize: 10, color: '#7dd3fc', background: 'rgba(56, 189, 248, 0.12)', borderRadius: 4, padding: '1px 6px' }}>
                {webSearch.query_sent}
              </span>
            )}
          </div>
          {webSearch.pii_redacted && (
            <span style={{ fontSize: 10, color: '#4ade80', background: 'rgba(16, 185, 129, 0.14)', borderRadius: 4, padding: '1px 6px' }}>
              PII Redacted
            </span>
          )}
        </div>

        {shown.length > 0 ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {shown.map((item, idx) => {
              const safeUrl = isSafeHttpUrl(item.url);
              return (
                <div
                  key={`${item.url || 'res'}-${idx}`}
                  style={{ background: '#090d16', border: '1px solid #1e293b', borderRadius: 6, padding: '8px 10px', display: 'flex', flexDirection: 'column', gap: 4 }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                    {safeUrl ? (
                      <a
                        href={item.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        style={{ color: '#38bdf8', fontSize: 12, fontWeight: 700, textDecoration: 'none', display: 'flex', alignItems: 'center', gap: 5 }}
                      >
                        <span>{item.title || item.url}</span>
                        <ExternalLink size={11} />
                      </a>
                    ) : (
                      <span style={{ color: '#e2e8f0', fontSize: 12, fontWeight: 700 }}>
                        {item.title || 'Untitled Source'}
                      </span>
                    )}
                    {item.url && (
                      <button
                        type="button"
                        onClick={() => handleCopyUrl(item.url)}
                        style={{ background: '#1e293b', border: '1px solid #334155', color: '#cbd5e1', borderRadius: 4, padding: '2px 6px', fontSize: 10, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 3 }}
                      >
                        {copiedUrl === item.url ? <Check size={10} color="#4ade80" /> : <Copy size={10} />}
                        {copiedUrl === item.url ? 'Copied' : 'URL'}
                      </button>
                    )}
                  </div>
                  {item.url && (
                    <div style={{ fontSize: 10, color: '#64748b', fontFamily: 'monospace', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {item.url}
                    </div>
                  )}
                  {item.snippet && (
                    <div style={{ fontSize: 11, color: '#cbd5e1', lineHeight: 1.45 }}>
                      {item.snippet}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        ) : (
          <div style={{ fontSize: 11, color: '#64748b' }}>No search results returned.</div>
        )}
      </div>
    );
  }

  if (webPage && typeof webPage === 'object') {
    const safeUrl = isSafeHttpUrl(webPage.url);
    return (
      <div
        data-testid="web-page-renderer"
        style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
            <Globe size={14} color="#38bdf8" />
            {safeUrl ? (
              <a
                href={webPage.url}
                target="_blank"
                rel="noopener noreferrer"
                style={{ color: '#38bdf8', fontSize: 12, fontWeight: 700, textDecoration: 'none', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
              >
                {webPage.url}
              </a>
            ) : (
              <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>
                {webPage.url || title || 'Web Page'}
              </span>
            )}
          </div>
          {webPage.truncated && (
            <span style={{ fontSize: 10, color: '#fbbf24', background: 'rgba(245, 158, 11, 0.14)', borderRadius: 4, padding: '1px 6px' }}>
              Truncated
            </span>
          )}
        </div>

        <pre
          style={{
            margin: 0,
            padding: 10,
            background: '#090d16',
            border: '1px solid #1e293b',
            borderRadius: 6,
            color: '#e2e8f0',
            fontSize: 11,
            lineHeight: 1.55,
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
            maxHeight: compact ? 180 : 340,
            overflow: 'auto',
          }}
        >
          {webPage.content || 'Empty page content.'}
        </pre>
      </div>
    );
  }

  return null;
}

// ---------------------------------------------------------------------------
// 5. MetricsMatrixRenderer
// ---------------------------------------------------------------------------
function toMatrixNumber(v) {
  if (v === null || v === undefined || v === '') return NaN;
  const n = Number(v);
  return Number.isFinite(n) ? n : NaN;
}

function normalizeMatrix(raw) {
  if (!raw) return null;
  if (Array.isArray(raw) && raw.length > 0 && Array.isArray(raw[0])) {
    const size = raw.length;
    return {
      labels: raw.map((_, i) => String(i)),
      values: raw.map((row) => row.map(toMatrixNumber)),
      isSymmetric: size === raw[0].length,
    };
  }
  if (typeof raw === 'object' && !Array.isArray(raw)) {
    if (Array.isArray(raw.values) && Array.isArray(raw.values[0])) {
      const labels = Array.isArray(raw.labels) ? raw.labels.map(String) : raw.values.map((_, i) => String(i));
      return { labels, values: raw.values.map((r) => r.map(toMatrixNumber)) };
    }
    const keys = Object.keys(raw);
    if (keys.length > 0 && keys.every((k) => raw[k] && typeof raw[k] === 'object' && !Array.isArray(raw[k]))) {
      const values = keys.map((rk) => keys.map((ck) => toMatrixNumber(raw[rk]?.[ck])));
      return { labels: keys, values };
    }
  }
  return null;
}

function getLeaderboardScoreKey(rows) {
  if (!Array.isArray(rows) || rows.length === 0) return null;
  const preferred = ['f1', 'f1_score', 'roc_auc', 'accuracy', 'r2', 'score', 'cv_mean', 'auc', 'rmse', 'mae'];
  const keys = Object.keys(rows[0] || {});
  for (const cand of preferred) {
    if (keys.includes(cand)) return cand;
  }
  return keys.find((k) => typeof rows[0][k] === 'number') || null;
}

export function MetricsMatrixRenderer({
  metrics,
  extendedMetrics,
  cvFolds,
  residualDiagnostics,
  thresholdTuning,
  leaderboard,
  matrix,
  title = 'Metrics & Diagnostics',
  compact = false,
}) {
  const kpiEntries = useMemo(() => {
    const merged = {
      ...(metrics && typeof metrics === 'object' && !Array.isArray(metrics) ? metrics : {}),
      ...(extendedMetrics && typeof extendedMetrics === 'object' && !Array.isArray(extendedMetrics) ? extendedMetrics : {}),
    };
    const skip = new Set([
      'records', 'rows', 'data', 'columns', 'leaderboard', 'models', 'model_comparison',
      'confusion_matrix', 'correlation_matrix', 'matrix', 'cv_folds', 'residual_diagnostics',
      'threshold_tuning_payload', 'classes', 'labels', 'warnings', 'assumptions',
    ]);
    return Object.entries(merged).filter(
      ([k, v]) => !skip.has(k) && v !== null && v !== undefined && v !== '' && (typeof v !== 'object')
    );
  }, [metrics, extendedMetrics]);

  const leaderboardRows = useMemo(() => {
    const raw =
      leaderboard ||
      extendedMetrics?.leaderboard ||
      extendedMetrics?.models ||
      extendedMetrics?.model_comparison ||
      metrics?.leaderboard ||
      null;
    if (!Array.isArray(raw) || raw.length === 0) return [];
    const scoreKey = getLeaderboardScoreKey(raw);
    if (!scoreKey) return raw;
    const lowerIsBetter = scoreKey === 'rmse' || scoreKey === 'mae' || scoreKey === 'loss';
    return [...raw].sort((a, b) => {
      const av = Number(a?.[scoreKey]);
      const bv = Number(b?.[scoreKey]);
      if (!Number.isFinite(av) && !Number.isFinite(bv)) return 0;
      if (!Number.isFinite(av)) return 1;
      if (!Number.isFinite(bv)) return -1;
      return lowerIsBetter ? av - bv : bv - av;
    });
  }, [leaderboard, extendedMetrics, metrics]);

  const matrixModel = useMemo(() => {
    const candidate =
      matrix ||
      extendedMetrics?.confusion_matrix ||
      extendedMetrics?.correlation_matrix ||
      metrics?.confusion_matrix ||
      metrics?.correlation_matrix ||
      null;
    const norm = normalizeMatrix(candidate);
    if (!norm) return null;
    const classLabels = extendedMetrics?.classes || extendedMetrics?.labels || metrics?.classes;
    if (Array.isArray(classLabels) && classLabels.length === norm.labels.length) {
      norm.labels = classLabels.map(String);
    }
    let min = Infinity;
    let max = -Infinity;
    norm.values.forEach((row) =>
      row.forEach((v) => {
        if (Number.isFinite(v)) {
          if (v < min) min = v;
          if (v > max) max = v;
        }
      })
    );
    return { ...norm, min: min === Infinity ? 0 : min, max: max === -Infinity ? 1 : max };
  }, [matrix, extendedMetrics, metrics]);

  const folds = Array.isArray(cvFolds) ? cvFolds : [];
  const resEntries =
    residualDiagnostics && typeof residualDiagnostics === 'object'
      ? Object.entries(residualDiagnostics).filter(([, v]) => v !== null && v !== undefined && typeof v !== 'object')
      : [];

  const hasContent =
    kpiEntries.length > 0 ||
    leaderboardRows.length > 0 ||
    Boolean(matrixModel) ||
    folds.length > 0 ||
    resEntries.length > 0 ||
    Boolean(thresholdTuning);

  if (!hasContent) return null;

  const shownKpis = compact ? kpiEntries.slice(0, 6) : kpiEntries.slice(0, 16);

  return (
    <div
      data-testid="metrics-matrix-renderer"
      style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 12 }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#38bdf8', fontSize: 12, fontWeight: 700 }}>
        <Activity size={14} />
        <span>{title}</span>
      </div>

      {shownKpis.length > 0 && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(120px, 1fr))', gap: 8 }}>
          {shownKpis.map(([key, value]) => (
            <div
              key={key}
              style={{ background: '#090d16', border: '1px solid #1e293b', borderRadius: 6, padding: '8px 10px' }}
            >
              <div style={{ fontSize: 10, color: '#64748b', textTransform: 'uppercase', fontWeight: 700, marginBottom: 3 }}>
                {key.replace(/_/g, ' ')}
              </div>
              <div style={{ fontSize: 13, fontWeight: 700, color: '#f8fafc', fontFamily: 'monospace' }}>
                {formatCellValue(value)}
              </div>
            </div>
          ))}
        </div>
      )}

      {leaderboardRows.length > 0 && (
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
            Model Leaderboard ({leaderboardRows.length})
          </div>
          <CompactPreviewTable
            columns={Object.keys(leaderboardRows[0] || {})}
            rows={leaderboardRows}
            maxRows={compact ? 5 : 15}
            maxHeight={220}
          />
        </div>
      )}

      {matrixModel && (
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
            Matrix ({matrixModel.values.length} × {matrixModel.values[0]?.length || 0})
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table style={{ borderCollapse: 'collapse', fontSize: 10 }}>
              <thead>
                <tr>
                  <th style={{ padding: '4px 6px', color: '#64748b' }} />
                  {matrixModel.labels.map((lbl, cIdx) => (
                    <th key={cIdx} style={{ padding: '4px 8px', color: '#94a3b8', fontWeight: 600 }}>
                      {lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrixModel.values.map((row, rIdx) => (
                  <tr key={rIdx}>
                    <th style={{ padding: '4px 8px', color: '#94a3b8', textAlign: 'right', fontWeight: 600 }}>
                      {matrixModel.labels[rIdx]}
                    </th>
                    {row.map((val, cIdx) => {
                      const denom = Math.max(1e-9, Math.abs(matrixModel.max - matrixModel.min));
                      const normRatio = Number.isFinite(val) ? Math.abs(val) / Math.max(Math.abs(matrixModel.max), Math.abs(matrixModel.min), 1) : 0;
                      const isNeg = Number.isFinite(val) && val < 0;
                      const alpha = Math.min(0.75, Math.max(0.08, (Number.isFinite(val) ? (val - matrixModel.min) / denom : 0) * 0.65));
                      const bg = isNeg
                        ? `rgba(239, 68, 68, ${Math.min(0.7, Math.max(0.12, normRatio * 0.65))})`
                        : `rgba(56, 189, 248, ${alpha})`;
                      return (
                        <td
                          key={cIdx}
                          style={{
                            padding: '5px 8px',
                            background: bg,
                            border: '1px solid #1e293b',
                            color: '#f8fafc',
                            textAlign: 'center',
                            fontFamily: 'monospace',
                            fontWeight: 600,
                          }}
                        >
                          {formatCellValue(val)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {folds.length > 0 && (
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
            Cross-Validation Folds ({folds.length})
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {folds.map((f, idx) => (
              <div
                key={idx}
                style={{ background: '#090d16', border: '1px solid #1e293b', borderRadius: 4, padding: '4px 8px', fontSize: 10, color: '#cbd5e1', fontFamily: 'monospace' }}
              >
                Fold {idx + 1}: {formatCellValue(typeof f === 'object' ? (f.score ?? f.value ?? f.f1 ?? f.r2 ?? JSON.stringify(f)) : f)}
              </div>
            ))}
          </div>
        </div>
      )}

      {resEntries.length > 0 && (
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
            Residual & Statistical Diagnostics
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(120px, 1fr))', gap: 6 }}>
            {resEntries.map(([k, v]) => (
              <div key={k} style={{ background: '#090d16', border: '1px solid #1e293b', borderRadius: 4, padding: '5px 8px' }}>
                <div style={{ fontSize: 9, color: '#64748b', textTransform: 'uppercase' }}>{k.replace(/_/g, ' ')}</div>
                <div style={{ fontSize: 11, color: '#e2e8f0', fontFamily: 'monospace' }}>{formatCellValue(v)}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {thresholdTuning && typeof thresholdTuning === 'object' && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, padding: '6px 8px', background: '#090d16', borderRadius: 6, border: '1px solid #1e293b', fontSize: 11 }}>
          <span style={{ color: '#7dd3fc', fontWeight: 700 }}>Threshold Calibration:</span>
          {thresholdTuning.baseline_threshold !== undefined && (
            <span style={{ color: '#cbd5e1' }}>Threshold: {formatCellValue(thresholdTuning.baseline_threshold)}</span>
          )}
          {thresholdTuning.brier_score !== undefined && (
            <span style={{ color: '#cbd5e1' }}>Brier: {formatCellValue(thresholdTuning.brier_score)}</span>
          )}
          {thresholdTuning.roc_auc !== undefined && (
            <span style={{ color: '#cbd5e1' }}>ROC-AUC: {formatCellValue(thresholdTuning.roc_auc)}</span>
          )}
          {thresholdTuning.pr_auc !== undefined && (
            <span style={{ color: '#cbd5e1' }}>PR-AUC: {formatCellValue(thresholdTuning.pr_auc)}</span>
          )}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// 6. JsonTreeRenderer
// ---------------------------------------------------------------------------
function JsonNode({ name, value, depth, defaultMaxDepth, forceExpand }) {
  const isArray = Array.isArray(value);
  const isObject = value !== null && typeof value === 'object';
  const [expanded, setExpanded] = useState(depth < defaultMaxDepth);
  const [showAllItems, setShowAllItems] = useState(false);

  const isOpen = forceExpand === true ? true : forceExpand === false ? false : expanded;

  if (!isObject) {
    let color = '#e2e8f0';
    let rendered = String(value);
    if (value === null || value === undefined) {
      color = '#94a3b8';
      rendered = String(value);
    } else if (typeof value === 'string') {
      color = '#86efac';
      rendered = `"${value}"`;
    } else if (typeof value === 'number') {
      color = '#fbbf24';
    } else if (typeof value === 'boolean') {
      color = '#c084fc';
    }

    return (
      <div style={{ paddingLeft: depth * 14, lineHeight: 1.55, wordBreak: 'break-word' }}>
        {name !== undefined && <span style={{ color: '#7dd3fc' }}>"{name}": </span>}
        <span style={{ color }}>{rendered}</span>
      </div>
    );
  }

  if (depth >= 16) {
    return (
      <div style={{ paddingLeft: depth * 14, color: '#94a3b8' }}>
        {name !== undefined && <span style={{ color: '#7dd3fc' }}>"{name}": </span>}
        {isArray ? `[Array(${value.length})]` : `{Object(${Object.keys(value).length})}`}
      </div>
    );
  }

  const entries = isArray ? value.map((v, i) => [i, v]) : Object.entries(value);
  const cap = showAllItems ? entries.length : 50;
  const visibleEntries = entries.slice(0, cap);

  return (
    <div style={{ lineHeight: 1.55 }}>
      <div
        onClick={() => setExpanded((prev) => !prev)}
        style={{ paddingLeft: depth * 14, cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 4, userSelect: 'none' }}
      >
        {isOpen ? <ChevronDown size={11} color="#64748b" /> : <ChevronRight size={11} color="#64748b" />}
        {name !== undefined && <span style={{ color: '#7dd3fc' }}>"{name}": </span>}
        <span style={{ color: '#94a3b8' }}>
          {isArray ? `[${entries.length}]` : `{${entries.length}}`}
        </span>
      </div>

      {isOpen && (
        <div>
          {visibleEntries.map(([k, v]) => (
            <JsonNode
              key={String(k)}
              name={isArray ? undefined : String(k)}
              value={v}
              depth={depth + 1}
              defaultMaxDepth={defaultMaxDepth}
              forceExpand={forceExpand}
            />
          ))}
          {entries.length > cap && (
            <div style={{ paddingLeft: (depth + 1) * 14 }}>
              <button
                type="button"
                onClick={() => setShowAllItems(true)}
                style={{ background: 'transparent', border: 'none', color: '#38bdf8', cursor: 'pointer', fontSize: 10, padding: 0 }}
              >
                Show {entries.length - cap} more items…
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function JsonTreeRenderer({ data, title = 'Structured Payload', maxDepth = 2, compact = false }) {
  const [copied, setCopied] = useState(false);
  const [forceExpand, setForceExpand] = useState(null);

  const handleCopy = async () => {
    try {
      const serialized = typeof data === 'string' ? data : JSON.stringify(data, null, 2);
      await navigator.clipboard?.writeText(serialized);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div
      data-testid="json-tree-renderer"
      style={{
        background: '#0c101d',
        border: '1px solid #1e293b',
        borderRadius: 8,
        overflow: 'hidden',
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          padding: '8px 12px',
          background: '#0f172a',
          borderBottom: '1px solid #1e293b',
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <Braces size={13} color="#38bdf8" />
          <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>{title}</span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <button
            type="button"
            onClick={() => setForceExpand((prev) => (prev === true ? false : true))}
            style={{ background: '#1e293b', color: '#cbd5e1', border: '1px solid #334155', borderRadius: 4, padding: '2px 7px', fontSize: 10, cursor: 'pointer' }}
          >
            {forceExpand === true ? 'Collapse All' : 'Expand All'}
          </button>
          <button
            type="button"
            onClick={handleCopy}
            style={{ background: '#1e293b', color: '#e2e8f0', border: '1px solid #334155', borderRadius: 4, padding: '2px 8px', fontSize: 10, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4 }}
          >
            {copied ? <Check size={10} color="#4ade80" /> : <Copy size={10} />}
            {copied ? 'Copied' : 'Copy JSON'}
          </button>
        </div>
      </div>

      <div
        style={{
          padding: 10,
          background: '#090d16',
          maxHeight: compact ? 210 : 380,
          overflow: 'auto',
          fontFamily: 'var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace)',
          fontSize: 11,
        }}
      >
        <JsonNode
          value={data}
          depth={0}
          defaultMaxDepth={maxDepth}
          forceExpand={forceExpand}
        />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Command / Python Terminal Output Helper
// ---------------------------------------------------------------------------
function ExecutionTerminalCard({ kind, payload, title, compact }) {
  const isCommand = kind === 'command_output';
  const exitCode = payload?.exit_code;
  const stdout = payload?.stdout || payload?.output || '';
  const stderr = payload?.stderr || payload?.error || '';
  const resultVal = payload?.result;

  return (
    <div
      data-testid={`${kind}-renderer`}
      style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          {isCommand ? <Terminal size={14} color="#38bdf8" /> : <Cpu size={14} color="#a855f7" />}
          <span style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>
            {title || (isCommand ? 'Command Output' : 'Python Execution Result')}
          </span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          {exitCode !== undefined && exitCode !== null && (
            <span
              style={{
                fontSize: 10,
                fontWeight: 700,
                padding: '1px 6px',
                borderRadius: 4,
                color: Number(exitCode) === 0 ? '#4ade80' : '#fca5a5',
                background: Number(exitCode) === 0 ? 'rgba(16, 185, 129, 0.14)' : 'rgba(239, 68, 68, 0.14)',
              }}
            >
              exit {exitCode}
            </span>
          )}
          {payload?.latency_ms !== undefined && (
            <span style={{ fontSize: 10, color: '#94a3b8' }}>{payload.latency_ms} ms</span>
          )}
        </div>
      </div>

      {resultVal !== undefined && resultVal !== null && (
        typeof resultVal === 'object' ? (
          <JsonTreeRenderer data={resultVal} title="Return Value" compact={compact} />
        ) : (
          <div style={{ padding: '6px 10px', background: '#090d16', border: '1px solid #1e293b', borderRadius: 6, color: '#86efac', fontFamily: 'monospace', fontSize: 11 }}>
            {String(resultVal)}
          </div>
        )
      )}

      {stdout && (
        <pre style={{ margin: 0, padding: 10, background: '#090d16', border: '1px solid #1e293b', borderRadius: 6, color: '#e2e8f0', fontSize: 11, maxHeight: compact ? 160 : 280, overflow: 'auto', whiteSpace: 'pre-wrap' }}>
          {stdout}
        </pre>
      )}

      {stderr && (
        <pre style={{ margin: 0, padding: 10, background: 'rgba(239, 68, 68, 0.08)', border: '1px solid rgba(239, 68, 68, 0.3)', borderRadius: 6, color: '#fca5a5', fontSize: 11, maxHeight: compact ? 140 : 240, overflow: 'auto', whiteSpace: 'pre-wrap' }}>
          {stderr}
        </pre>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// 7. DisplayBundleRenderer (Priority MIME Registry Dispatcher)
// ---------------------------------------------------------------------------
function inferKindFromMimeOrType(block) {
  const mime = String(block?.mime || block?.mime_type || '').toLowerCase();
  const kind = String(block?.kind || block?.type || '').toLowerCase();
  if (mime.includes('profile=mcp-app') || kind === 'mcp_app') return 'mcp_app';
  if (mime.includes('text/html') || kind === 'html_sandbox') return 'html_sandbox';
  if (mime.includes('echarts') || kind === 'echarts') return 'echarts';
  if (mime.includes('plotly') || kind === 'plotly' || kind === 'plot' || kind === 'chart') return 'plotly';
  if (mime.startsWith('image/') || kind === 'png' || kind === 'image') return 'png';
  if (mime.includes('diff') || kind === 'diff') return 'diff';
  if (mime.includes('document') || kind === 'document' || kind === 'document_preview') return 'document';
  if (mime.includes('file') || kind === 'file' || kind === 'file_download') return 'file';
  if (mime.includes('web') || kind === 'web' || kind === 'web_search' || kind === 'web_page') return 'web';
  if (mime.includes('metrics') || kind === 'metrics' || kind === 'ml_metrics') return 'metrics';
  if (mime.includes('grid') || kind === 'grid' || kind === 'table') return 'grid';
  if (mime === 'text/markdown' || kind === 'markdown') return 'markdown';
  if (kind === 'command_output' || kind === 'python_result') return kind;
  if (kind === 'system_info' || kind === 'reconciliation_report') return kind;
  if (mime.includes('sql') || kind === 'code' || kind === 'sql') return 'code';
  return 'json';
}

function synthesizeBlocksFromPresentation(presentation) {
  if (!presentation || typeof presentation !== 'object') return [];
  const blocks = [];

  if (presentation.html_sandbox) {
    const htmlPayload = typeof presentation.html_sandbox === 'string'
      ? { html: presentation.html_sandbox }
      : presentation.html_sandbox;
    blocks.push({ kind: 'html_sandbox', title: htmlPayload.title || presentation.title, data: htmlPayload, priority: 95 });
  }
  if (presentation.echarts_option) {
    blocks.push({ kind: 'echarts', title: presentation.title, data: presentation.echarts_option, priority: 90 });
  }
  if (presentation.plotly_spec || presentation.plot_image) {
    blocks.push({
      kind: 'plotly',
      title: presentation.title,
      data: {
        plotly_spec: presentation.plotly_spec,
        echarts_option: presentation.echarts_option,
        plot_image: presentation.plot_image,
      },
      priority: 88,
    });
  }
  if (presentation.diff) {
    blocks.push({ kind: 'diff', title: presentation.title, data: presentation.diff, priority: 80 });
  }
  if (presentation.document_preview) {
    blocks.push({ kind: 'document', title: presentation.title, data: presentation.document_preview, priority: 78 });
  }
  if (presentation.download_url || presentation.raw_content?.file || presentation.raw_content?.output_path) {
    const fileData = {
      ...(presentation.raw_content?.file && typeof presentation.raw_content.file === 'object' ? presentation.raw_content.file : {}),
      ...(presentation.raw_content || {}),
      download_url: presentation.download_url || presentation.raw_content?.download_url,
      receipt_id: presentation.receipt_id || presentation.raw_content?.receipt_id,
    };
    blocks.push({ kind: 'file', title: presentation.title, data: fileData, priority: 75 });
  }
  if (
    presentation.extended_metrics ||
    (Array.isArray(presentation.cv_folds) && presentation.cv_folds.length > 0) ||
    presentation.residual_diagnostics ||
    presentation.threshold_tuning_payload ||
    (presentation.metrics && Object.keys(presentation.metrics).length > 0)
  ) {
    blocks.push({
      kind: 'metrics',
      title: presentation.title || 'Metrics & Diagnostics',
      data: {
        metrics: presentation.metrics,
        extended_metrics: presentation.extended_metrics,
        cv_folds: presentation.cv_folds,
        residual_diagnostics: presentation.residual_diagnostics,
        threshold_tuning_payload: presentation.threshold_tuning_payload,
      },
      priority: 72,
    });
  }
  if (Array.isArray(presentation.output_tables) && presentation.output_tables.length > 0) {
    blocks.push({ kind: 'grid', title: presentation.output_tables[0]?.name || presentation.title, data: presentation.output_tables[0], priority: 68 });
  }
  if (presentation.web_search || presentation.web_page) {
    blocks.push({
      kind: 'web',
      title: presentation.title,
      data: { web_search: presentation.web_search, web_page: presentation.web_page },
      priority: 65,
    });
  }
  if (presentation.command_output) {
    blocks.push({ kind: 'command_output', title: presentation.title, data: presentation.command_output, priority: 60 });
  }
  if (presentation.python_result) {
    blocks.push({ kind: 'python_result', title: presentation.title, data: presentation.python_result, priority: 60 });
  }
  if (presentation.system_info) {
    blocks.push({ kind: 'system_info', title: presentation.title || 'System Info', data: presentation.system_info, priority: 58 });
  }
  if (presentation.reconciliation_report) {
    blocks.push({ kind: 'reconciliation_report', title: presentation.title || 'Reconciliation Report', data: presentation.reconciliation_report, priority: 58 });
  }
  if (presentation.reproducible_code || presentation.executed_sql) {
    blocks.push({ kind: 'code', title: 'Code / SQL', data: presentation.reproducible_code || presentation.executed_sql, priority: 50 });
  }
  if (presentation.markdown) {
    blocks.push({ kind: 'markdown', title: presentation.title || 'Markdown', data: presentation.markdown, priority: 55 });
  }
  if (presentation.raw_content && Object.keys(presentation.raw_content).length > 0) {
    blocks.push({ kind: 'json', title: 'Raw Payload', data: presentation.raw_content, priority: 10 });
  }
  return blocks;
}

function getBlockLabel(kind) {
  switch (kind) {
    case 'mcp_app': return 'MCP App';
    case 'html_sandbox': return 'Widget';
    case 'echarts': return 'ECharts';
    case 'plotly': return 'Chart';
    case 'png': return 'Image';
    case 'diff': return 'Diff';
    case 'document': return 'Document';
    case 'file': return 'File';
    case 'metrics': return 'Metrics';
    case 'grid': return 'Table';
    case 'web': return 'Web';
    case 'command_output': return 'Terminal';
    case 'python_result': return 'Python';
    case 'system_info': return 'System';
    case 'reconciliation_report': return 'Reconcile';
    case 'code': return 'Code';
    case 'markdown': return 'Markdown';
    default: return 'JSON';
  }
}

export function DisplayBundleRenderer({
  bundle,
  presentation,
  compact = false,
  apiBase,
  authHeaders,
  onZoomImage,
  onWidgetMessage,
  onOpenReceipt,
  onOpenFilePreview,
  onExpandToCanvas,
}) {
  const [activeBlockIdx, setActiveBlockIdx] = useState(0);
  const [showRawJson, setShowRawJson] = useState(false);

  const sortedBlocks = useMemo(() => {
    const rawList =
      Array.isArray(bundle) && bundle.length > 0
        ? bundle
        : Array.isArray(presentation?.display_bundle) && presentation.display_bundle.length > 0
          ? presentation.display_bundle
          : synthesizeBlocksFromPresentation(presentation);

    return rawList
      .filter((b) => b && typeof b === 'object')
      .map((b, idx) => {
        const kind = inferKindFromMimeOrType(b);
        const priority = Number.isFinite(Number(b.priority))
          ? Number(b.priority)
          : (DEFAULT_PRIORITY_BY_KIND[kind] ?? 20);
        return {
          ...b,
          _kind: kind,
          _priority: priority,
          _idx: idx,
          _payload: b.data !== undefined ? b.data : (b.payload !== undefined ? b.payload : b),
        };
      })
      .sort((a, b) => b._priority - a._priority);
  }, [bundle, presentation]);

  const renderSingleBlock = (block) => {
    if (!block) return null;
    const kind = block._kind;
    const payload = block._payload;
    const blockTitle = block.title || presentation?.title;

    if (kind === 'mcp_app' || kind === 'html_sandbox') {
      const html = typeof payload === 'string' ? payload : (payload?.html || payload?.text || '');
      return (
        <SandboxedHtmlWidget
          html={html}
          title={blockTitle || 'Interactive Widget'}
          profile={kind === 'mcp_app' ? 'mcp-app' : 'sandbox'}
          onWidgetMessage={onWidgetMessage}
          compact={compact}
        />
      );
    }

    if (kind === 'echarts') {
      return (
        <EChartsCanvas
          option={payload?.echarts_option || payload?.option || payload}
          spec={payload?.plotly_spec || presentation?.plotly_spec}
          title={blockTitle}
          height={compact ? 230 : 320}
          onZoomImage={onZoomImage}
        />
      );
    }

    if (kind === 'plotly' || kind === 'png') {
      const spec = payload?.plotly_spec || (Array.isArray(payload?.data) ? payload : presentation?.plotly_spec);
      const echartsOpt = payload?.echarts_option || presentation?.echarts_option;
      const img = payload?.plot_image || payload?.image_base64 || (typeof payload === 'string' ? payload : presentation?.plot_image);
      return (
        <InteractiveChart
          spec={spec}
          echartsOption={echartsOpt}
          fallbackImage={img}
          title={blockTitle}
          height={compact ? 230 : 320}
          onZoomImage={onZoomImage}
        />
      );
    }

    if (kind === 'diff') {
      return <DiffBlockRenderer diff={payload} title={blockTitle} compact={compact} />;
    }

    if (kind === 'file') {
      return (
        <FileDownloadCardRenderer
          file={payload}
          title={blockTitle}
          apiBase={apiBase}
          authHeaders={authHeaders}
          onOpenReceipt={onOpenReceipt}
          compact={compact}
        />
      );
    }

    if (kind === 'document') {
      return <DocumentPreviewRenderer doc={payload} title={blockTitle} compact={compact} />;
    }

    if (kind === 'web') {
      const ws = payload?.web_search || (Array.isArray(payload?.results) ? payload : null);
      const wp = payload?.web_page || (payload?.content && payload?.url ? payload : null);
      return <WebCitationRenderer webSearch={ws} webPage={wp} title={blockTitle} compact={compact} />;
    }

    if (kind === 'metrics') {
      return (
        <MetricsMatrixRenderer
          metrics={payload?.metrics || payload}
          extendedMetrics={payload?.extended_metrics || presentation?.extended_metrics}
          cvFolds={payload?.cv_folds || presentation?.cv_folds}
          residualDiagnostics={payload?.residual_diagnostics || presentation?.residual_diagnostics}
          thresholdTuning={payload?.threshold_tuning_payload || presentation?.threshold_tuning_payload}
          leaderboard={payload?.leaderboard}
          matrix={payload?.matrix}
          title={blockTitle || 'Metrics & Diagnostics'}
          compact={compact}
        />
      );
    }

    if (kind === 'grid') {
      const cols = payload?.columns || [];
      const rows = payload?.rows || payload?.records || [];
      return (
        <div
          data-testid="grid-block-renderer"
          style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: '#38bdf8', display: 'flex', alignItems: 'center', gap: 6 }}>
              <TableIcon size={13} />
              {blockTitle || 'Result Table'}
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span style={{ fontSize: 10, color: '#94a3b8' }}>
                {Number(payload?.row_count ?? rows.length).toLocaleString()} rows
              </span>
              {typeof onOpenFilePreview === 'function' && (
                <button
                  type="button"
                  onClick={() => onOpenFilePreview(payload)}
                  style={{ background: '#1e293b', color: '#7dd3fc', border: '1px solid #334155', borderRadius: 4, padding: '2px 8px', fontSize: 10, cursor: 'pointer' }}
                >
                  Inspect Table
                </button>
              )}
            </div>
          </div>
          <CompactPreviewTable columns={cols} rows={rows} maxRows={compact ? 10 : 50} maxHeight={compact ? 220 : 360} />
        </div>
      );
    }

    if (kind === 'command_output' || kind === 'python_result') {
      return <ExecutionTerminalCard kind={kind} payload={payload} title={blockTitle} compact={compact} />;
    }

    if (kind === 'code') {
      const codeStr = typeof payload === 'string' ? payload : (payload?.code || payload?.sql || JSON.stringify(payload, null, 2));
      return (
        <div style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, fontWeight: 700, color: '#7dd3fc', marginBottom: 6 }}>
            <Code size={12} /> {blockTitle || 'Code / SQL'}
          </div>
          <pre style={{ margin: 0, padding: 10, background: '#090d16', border: '1px solid #1e293b', borderRadius: 6, color: '#e2e8f0', fontSize: 11, overflow: 'auto', maxHeight: compact ? 180 : 320 }}>
            {codeStr}
          </pre>
        </div>
      );
    }

    if (kind === 'markdown') {
      return <MarkdownBlockRenderer value={payload} title={blockTitle || 'Markdown'} />;
    }

    return <JsonTreeRenderer data={payload} title={blockTitle || getBlockLabel(kind)} compact={compact} />;
  };

  if (sortedBlocks.length === 0) {
    return (
      <div style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 14, color: '#64748b', fontSize: 12 }}>
        No renderable output blocks in this artifact.
      </div>
    );
  }

  // Compact mode (inline chat): single active block + pill switcher + optional Canvas expand trigger
  if (compact) {
    const safeIdx = Math.max(0, Math.min(activeBlockIdx, sortedBlocks.length - 1));
    const current = sortedBlocks[safeIdx];
    return (
      <div data-testid="display-bundle-compact" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        {(sortedBlocks.length > 1 || typeof onExpandToCanvas === 'function') && (
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexWrap: 'wrap' }}>
              {sortedBlocks.map((b, idx) => (
                <button
                  key={`${b._kind}-${idx}`}
                  type="button"
                  onClick={() => setActiveBlockIdx(idx)}
                  style={{
                    background: idx === safeIdx ? '#1e293b' : '#090d16',
                    color: idx === safeIdx ? '#38bdf8' : '#94a3b8',
                    border: idx === safeIdx ? '1px solid #38bdf8' : '1px solid #1e293b',
                    borderRadius: 4,
                    padding: '2px 8px',
                    fontSize: 10,
                    fontWeight: idx === safeIdx ? 700 : 500,
                    cursor: 'pointer',
                  }}
                >
                  {getBlockLabel(b._kind)}
                </button>
              ))}
            </div>
            {typeof onExpandToCanvas === 'function' && (
              <button
                type="button"
                onClick={() => onExpandToCanvas(presentation)}
                style={{
                  background: '#1e293b',
                  color: '#38bdf8',
                  border: '1px solid #334155',
                  borderRadius: 4,
                  padding: '2px 8px',
                  fontSize: 10,
                  fontWeight: 600,
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 4,
                }}
              >
                <Maximize2 size={10} /> Open in Canvas
              </button>
            )}
          </div>
        )}
        {renderSingleBlock(current)}
      </div>
    );
  }

  // Full Canvas mode: render primary structured blocks cleanly, keeping raw JSON behind toggle when rich blocks exist
  const richBlocks = sortedBlocks.filter((b) => b._kind !== 'json');
  const jsonBlocks = sortedBlocks.filter((b) => b._kind === 'json');
  const primaryBlocks = richBlocks.length > 0 ? richBlocks : jsonBlocks;

  return (
    <div data-testid="display-bundle-full" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {primaryBlocks.map((block, idx) => (
        <div key={`${block._kind}-${block._idx}-${idx}`}>
          {renderSingleBlock(block)}
        </div>
      ))}

      {richBlocks.length > 0 && jsonBlocks.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <button
            type="button"
            onClick={() => setShowRawJson((prev) => !prev)}
            style={{
              alignSelf: 'flex-start',
              background: '#0f172a',
              color: '#94a3b8',
              border: '1px solid #1e293b',
              borderRadius: 4,
              padding: '4px 10px',
              fontSize: 11,
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: 6,
            }}
          >
            <Braces size={12} />
            {showRawJson ? 'Hide Raw JSON Payload' : 'Show Raw JSON Payload'}
          </button>
          {showRawJson && jsonBlocks.map((jb, idx) => (
            <div key={`json-${jb._idx}-${idx}`}>{renderSingleBlock(jb)}</div>
          ))}
        </div>
      )}
    </div>
  );
}

export default DisplayBundleRenderer;
