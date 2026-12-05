import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Code2, Copy, Check, Maximize2, Minimize2, Shield, ExternalLink } from 'lucide-react';

export const SANDBOX_CSP =
  "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'; object-src 'none'; frame-src 'none'; worker-src 'none'; media-src 'none'; base-uri 'none'; form-action 'none'; navigate-to 'none';";

const MIN_WIDGET_HEIGHT = 140;
const MAX_WIDGET_HEIGHT = 680;

const BASE_DARK_CSS = `
  html, body {
    margin: 0;
    padding: 12px;
    background: #090d16;
    color: #e2e8f0;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
    line-height: 1.5;
    box-sizing: border-box;
    overflow-x: auto;
  }
  *, *::before, *::after { box-sizing: inherit; }
  a { color: #38bdf8; }
  table { border-collapse: collapse; width: 100%; font-size: 12px; }
  th, td { border: 1px solid #1e293b; padding: 6px 8px; text-align: left; }
  th { background: #0f172a; color: #7dd3fc; font-weight: 600; }
  button, input, select {
    background: #0f172a;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 12px;
  }
  button { cursor: pointer; }
  button:hover { border-color: #38bdf8; }
  svg { max-width: 100%; height: auto; }
`;

const RESIZE_BRIDGE_SCRIPT = `
(function() {
  var lastHeight = 0;
  function postHeight() {
    var body = document.body;
    var docEl = document.documentElement;
    var h = Math.max(
      body ? body.scrollHeight : 0,
      docEl ? docEl.scrollHeight : 0,
      body ? Math.ceil(body.getBoundingClientRect().height) : 0
    );
    if (h > 0 && Math.abs(h - lastHeight) > 2) {
      lastHeight = h;
      window.parent.postMessage({
        jsonrpc: '2.0',
        method: 'ui/notifications/size-changed',
        params: { height: h }
      }, '*');
    }
  }
  if (typeof ResizeObserver !== 'undefined' && document.documentElement) {
    var ro = new ResizeObserver(postHeight);
    ro.observe(document.documentElement);
    if (document.body) ro.observe(document.body);
  }
  window.addEventListener('load', postHeight);
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', postHeight);
  } else {
    postHeight();
  }
})();
`;

export function wrapSandboxedHtml(rawHtml) {
  if (typeof rawHtml !== 'string' || !rawHtml.trim()) return '';

  // Strip any existing CSP meta tags so our strict sandbox CSP stays authoritative.
  const withoutExistingCsp = rawHtml.replace(
    /<meta\b[^>]*http-equiv\s*=\s*["']?content-security-policy["']?[^>]*>/gi,
    ''
  );

  let extraHead = '';
  let bodyContent = withoutExistingCsp;

  const headMatch = withoutExistingCsp.match(/<head\b[^>]*>([\s\S]*?)<\/head>/i);
  if (headMatch) {
    extraHead = headMatch[1] || '';
    bodyContent =
      withoutExistingCsp.slice(0, headMatch.index) +
      withoutExistingCsp.slice(headMatch.index + headMatch[0].length);
  }

  const bodyMatch = bodyContent.match(/<body\b[^>]*>([\s\S]*)<\/body>/i);
  if (bodyMatch) {
    bodyContent = bodyMatch[1] || '';
  } else {
    bodyContent = bodyContent
      .replace(/<!doctype[^>]*>/gi, '')
      .replace(/<\/?html\b[^>]*>/gi, '')
      .replace(/<\/?body\b[^>]*>/gi, '');
  }

  return [
    '<!DOCTYPE html>',
    '<html lang="en">',
    '<head>',
    `<meta http-equiv="Content-Security-Policy" content="${SANDBOX_CSP}">`,
    '<meta charset="utf-8">',
    `<style>${BASE_DARK_CSS}</style>`,
    extraHead,
    '</head>',
    '<body>',
    bodyContent,
    `<script>${RESIZE_BRIDGE_SCRIPT}</script>`,
    '</body>',
    '</html>',
  ].join('\n');
}

function isSafeWidgetUrl(rawUrl) {
  if (typeof rawUrl !== 'string') return false;
  try {
    const parsed = new URL(rawUrl.trim());
    return (parsed.protocol === 'https:' || parsed.protocol === 'http:')
      && Boolean(parsed.hostname)
      && !parsed.username
      && !parsed.password;
  } catch {
    return false;
  }
}

export default function SandboxedHtmlWidget({
  html,
  title = 'Sandboxed Widget',
  profile = 'sandbox',
  initialHeight = 260,
  onWidgetMessage,
  onOpenLink,
  onExpand,
  compact = false,
}) {
  const iframeRef = useRef(null);
  const clampedInitial = Math.max(
    MIN_WIDGET_HEIGHT,
    Math.min(MAX_WIDGET_HEIGHT, Number(initialHeight) || 260)
  );
  const [frameHeight, setFrameHeight] = useState(clampedInitial);
  const [expanded, setExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const [linkNotice, setLinkNotice] = useState(null);

  const wrappedHtml = useMemo(() => wrapSandboxedHtml(html), [html]);

  useEffect(() => {
    setFrameHeight(clampedInitial);
  }, [clampedInitial, wrappedHtml]);

  useEffect(() => {
    const handleMessage = (event) => {
      const iframeWin = iframeRef.current?.contentWindow;
      if (!iframeWin || event.source !== iframeWin) {
        return;
      }
      const msg = event.data;
      if (!msg || typeof msg !== 'object' || msg.jsonrpc !== '2.0') {
        return;
      }

      if (msg.method === 'ui/notifications/size-changed') {
        const rawH = Number(msg.params?.height);
        if (Number.isFinite(rawH) && rawH > 0) {
          const clamped = Math.max(MIN_WIDGET_HEIGHT, Math.min(MAX_WIDGET_HEIGHT, Math.ceil(rawH)));
          setFrameHeight(clamped);
        }
        return;
      }

      if (msg.method === 'ui/message') {
        const params = msg.params;
        const text =
          typeof params === 'string'
            ? params
            : (params?.text ?? params?.message ?? (params ? JSON.stringify(params) : ''));
        if (text && typeof onWidgetMessage === 'function') {
          onWidgetMessage(String(text));
        }
        return;
      }

      if (msg.method === 'ui/open-link') {
        const targetUrl = String(msg.params?.url || '').trim();
        if (isSafeWidgetUrl(targetUrl)) {
          setLinkNotice({ safe: true, url: targetUrl });
          if (typeof onOpenLink === 'function') {
            onOpenLink(targetUrl);
          } else if (typeof onWidgetMessage === 'function') {
            onWidgetMessage(`Widget requested link: ${targetUrl}`);
          }
        } else {
          setLinkNotice({ safe: false, url: targetUrl || '(empty URL)' });
        }
      }
    };

    window.addEventListener('message', handleMessage);
    return () => window.removeEventListener('message', handleMessage);
  }, [onWidgetMessage, onOpenLink]);

  const handleCopyHtml = async () => {
    if (typeof html !== 'string' || !html) return;
    try {
      await navigator.clipboard?.writeText(html);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleToggleExpand = () => {
    if (typeof onExpand === 'function') {
      onExpand();
      return;
    }
    setExpanded((prev) => !prev);
  };

  if (!wrappedHtml) {
    return (
      <div
        data-testid="sandboxed-html-widget-empty"
        style={{
          background: '#0c101d',
          border: '1px solid #1e293b',
          borderRadius: 8,
          padding: 14,
          color: '#64748b',
          fontSize: 12,
        }}
      >
        No HTML widget payload available.
      </div>
    );
  }

  const effectiveHeight = expanded ? Math.max(frameHeight, 540) : (compact ? Math.min(frameHeight, 360) : frameHeight);
  const badgeLabel = profile === 'mcp-app' ? 'MCP App' : 'Sandboxed Widget';

  return (
    <div
      data-testid="sandboxed-html-widget"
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
          <Shield size={13} color="#38bdf8" />
          <span
            style={{
              fontSize: 12,
              fontWeight: 700,
              color: '#f8fafc',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
            }}
          >
            {title || 'Sandboxed Widget'}
          </span>
          <span
            style={{
              fontSize: 10,
              fontWeight: 600,
              color: '#7dd3fc',
              background: 'rgba(56, 189, 248, 0.12)',
              border: '1px solid rgba(56, 189, 248, 0.25)',
              borderRadius: 4,
              padding: '1px 6px',
            }}
          >
            {badgeLabel}
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <button
            type="button"
            onClick={handleCopyHtml}
            title="Copy raw HTML"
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
            {copied ? 'Copied' : 'Copy HTML'}
          </button>

          <button
            type="button"
            onClick={handleToggleExpand}
            title={expanded ? 'Restore height' : 'Expand widget'}
            style={{
              background: '#1e293b',
              color: '#38bdf8',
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
            {expanded ? <Minimize2 size={11} /> : <Maximize2 size={11} />}
            {expanded ? 'Collapse' : 'Expand'}
          </button>
        </div>
      </div>

      {linkNotice && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 8,
            padding: '6px 12px',
            fontSize: 11,
            background: linkNotice.safe ? 'rgba(56, 189, 248, 0.08)' : 'rgba(239, 68, 68, 0.12)',
            borderBottom: '1px solid #1e293b',
            color: linkNotice.safe ? '#7dd3fc' : '#fca5a5',
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: 6, overflow: 'hidden', textOverflow: 'ellipsis' }}>
            <ExternalLink size={12} />
            {linkNotice.safe ? `Blocked auto-popup for safe link: ${linkNotice.url}` : `Blocked unsafe link scheme: ${linkNotice.url}`}
          </span>
          <button
            type="button"
            onClick={() => setLinkNotice(null)}
            style={{ background: 'transparent', border: 'none', color: '#94a3b8', cursor: 'pointer', fontSize: 11 }}
          >
            Dismiss
          </button>
        </div>
      )}

      <iframe
        ref={iframeRef}
        title={title || 'Sandboxed Widget'}
        sandbox="allow-scripts"
        srcDoc={wrappedHtml}
        style={{
          width: '100%',
          height: effectiveHeight,
          border: 'none',
          background: '#090d16',
          display: 'block',
        }}
      />

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '4px 12px',
          background: '#090d16',
          borderTop: '1px solid #1e293b',
          fontSize: 10,
          color: '#64748b',
        }}
      >
        <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <Code2 size={10} /> Isolated sandbox (no origin / no outbound network)
        </span>
        <span>{effectiveHeight}px</span>
      </div>
    </div>
  );
}
