import { ExternalLink, Check, Copy, GitBranch } from 'lucide-react';
import katex from 'katex';
import { toCopyableFilePath } from './copilotHelpers';

const TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{1,}:?\s*\|)+\s*(?::?-{1,}:?\s*)?$/;
const INLINE_MATH_ONLY_RE = /(\$\$(?:\\\$|[^$\n])+?\$\$|(?<!\\)(?<!\$)(?<!\d)\$(?!\$)(?!\s)(?:\\\$|[^$\n])+?(?<!\s)(?<!\\)\$(?!\$)(?!\d))/g;
const INLINE_MATH_START_RE = /^(?:\$\$(?:\\\$|[^$\n])+?\$\$|\$(?!\$)(?!\s)(?:\\\$|[^$\n])+?(?<!\s)(?<!\\)\$(?!\$)(?!\d))/;

const CODE_BADGE_STYLE = {
  background: 'rgba(52, 211, 153, 0.12)',
  color: '#6ee7b7',
  padding: '1px 5px',
  borderRadius: 4,
  fontSize: '0.91em',
  fontFamily: 'var(--font-mono)',
};

const isLikelyInlineMath = (rawInner) => {
  const expr = String(rawInner || '').trim();
  if (!expr) return false;
  if (/^\d[\d,.\s]*$/.test(expr)) return false;
  if (/^\d/.test(expr) && !/[\\^_=<>+\-*/{}()a-zA-Z]/.test(expr)) return false;
  return true;
};

const renderMathHtml = (expr, displayMode) => {
  const cleaned = String(expr || '').trim();
  if (!cleaned) return null;
  try {
    return katex.renderToString(cleaned, {
      displayMode,
      throwOnError: false,
      strict: 'ignore',
      output: 'htmlAndMathml',
      trust: false,
      maxExpand: 200,
    });
  } catch (err) {
    console.warn('KaTeX render fallback:', err?.message || err);
    return null;
  }
};

const renderInlineMathNode = (rawToken, key) => {
  const isDouble = rawToken.startsWith('$$') && rawToken.endsWith('$$') && rawToken.length > 4;
  const inner = isDouble ? rawToken.slice(2, -2) : rawToken.slice(1, -1);
  if (!isLikelyInlineMath(inner)) return rawToken;
  const html = renderMathHtml(inner, false);
  if (!html) {
    return (
      <code key={key} style={CODE_BADGE_STYLE}>
        {rawToken}
      </code>
    );
  }
  return (
    <span
      key={key}
      className="dp-math-inline"
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};

const renderTextWithMath = (str, keyPrefix) => {
  const raw = String(str ?? '');
  if (!raw.includes('$')) return raw;
  return raw.split(INLINE_MATH_ONLY_RE).map((seg, idx) => {
    if (!seg) return null;
    if (
      (seg.startsWith('$$') && seg.endsWith('$$') && seg.length > 4) ||
      (seg.startsWith('$') && seg.endsWith('$') && seg.length > 2)
    ) {
      return renderInlineMathNode(seg, `${keyPrefix}-m-${idx}`);
    }
    return seg;
  });
};

const matchDisplayMathBlock = (lines, startIdx) => {
  const line = lines[startIdx];
  const singleDollar = line.match(/^\s*\$\$(.+?)\$\$\s*$/);
  if (singleDollar) {
    return { content: singleDollar[1].trim(), raw: line, nextIdx: startIdx + 1 };
  }
  const singleBracket = line.match(/^\s*\\\[(.+?)\\\]\s*$/);
  if (singleBracket) {
    return { content: singleBracket[1].trim(), raw: line, nextIdx: startIdx + 1 };
  }

  const openDollar = line.match(/^\s*\$\$(.*)$/);
  const openBracket = !openDollar ? line.match(/^\s*\\\[(.*)$/) : null;
  if (!openDollar && !openBracket) return null;

  const closeRe = openDollar ? /^(.*?)\$\$\s*$/ : /^(.*?)\\\]\s*$/;
  const head = (openDollar ? openDollar[1] : openBracket[1]).trim();
  const body = head ? [head] : [];

  for (let j = startIdx + 1; j < lines.length; j += 1) {
    if (/^\s*```/.test(lines[j])) break;
    const closeMatch = lines[j].match(closeRe);
    if (closeMatch) {
      const tail = closeMatch[1].trim();
      if (tail) body.push(tail);
      return {
        content: body.join('\n').trim(),
        raw: lines.slice(startIdx, j + 1).join('\n'),
        nextIdx: j + 1,
      };
    }
    body.push(lines[j]);
  }
  return null;
};

const splitTableRow = (line) => {
  const src = String(line || '').trim();
  let start = src.startsWith('|') ? 1 : 0;
  let end = src.length;
  if (end > start && src.endsWith('|') && src[end - 2] !== '\\') {
    end -= 1;
  }

  const cells = [];
  let cur = '';
  for (let idx = start; idx < end; idx += 1) {
    const ch = src[idx];
    if (ch === '\\' && idx + 1 < end && src[idx + 1] === '|') {
      cur += '|';
      idx += 1;
      continue;
    }
    if (ch === '`') {
      const closeTick = src.indexOf('`', idx + 1);
      if (closeTick !== -1 && closeTick < end) {
        cur += src.slice(idx, closeTick + 1);
        idx = closeTick;
        continue;
      }
    }
    if (ch === '$' && src[idx - 1] !== '\\') {
      const mathMatch = src.slice(idx, end).match(INLINE_MATH_START_RE);
      if (mathMatch) {
        const tok = mathMatch[0];
        const inner = tok.startsWith('$$') ? tok.slice(2, -2) : tok.slice(1, -1);
        if (isLikelyInlineMath(inner)) {
          cur += tok;
          idx += tok.length - 1;
          continue;
        }
      }
    }
    if (ch === '|') {
      cells.push(cur.trim());
      cur = '';
      continue;
    }
    cur += ch;
  }
  cells.push(cur.trim());
  return cells;
};

const isBlockBoundaryLine = (line) =>
  !line.trim() ||
  /^\s*```/.test(line) ||
  /^\s*(?:---|\*\*\*|___)\s*$/.test(line) ||
  /^\s*(#{1,4})\s+/.test(line) ||
  /^\s*>\s?/.test(line) ||
  /^\s*[-*•]\s+/.test(line) ||
  /^\s*\d+\.\s+/.test(line);

const matchTableBlock = (lines, startIdx) => {
  if (startIdx + 1 >= lines.length) return null;
  const headerLine = lines[startIdx];
  const sepLine = lines[startIdx + 1];
  if (!headerLine.includes('|') || !TABLE_SEP_RE.test(sepLine)) return null;

  const headers = splitTableRow(headerLine);
  const sepCells = splitTableRow(sepLine);
  if (headers.length === 0 || sepCells.length !== headers.length) return null;

  const alignments = sepCells.map((cell) => {
    const trimmed = cell.trim();
    if (trimmed.startsWith(':') && trimmed.endsWith(':')) return 'center';
    if (trimmed.endsWith(':')) return 'right';
    return 'left';
  });

  const rows = [];
  let j = startIdx + 2;
  while (j < lines.length) {
    const rowLine = lines[j];
    if (isBlockBoundaryLine(rowLine) || !rowLine.includes('|') || matchDisplayMathBlock(lines, j)) {
      break;
    }
    const rawCells = splitTableRow(rowLine);
    rows.push(headers.map((_, cIdx) => rawCells[cIdx] ?? ''));
    j += 1;
  }

  return { headers, alignments, rows, nextIdx: j };
};

const summarizeMermaidSource = (source) => {
  const lines = String(source || '')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('%%'));

  const diagramType = lines[0] || 'mermaid';
  const nodeIds = new Set();
  const nodeLabels = new Map();
  const rawEdges = [];

  const registerNodeToken = (raw) => {
    const t = String(raw || '').trim();
    const labelMatch = t.match(/^([A-Za-z0-9_.-]+)\s*(?:\[\[?|\[|\(\(?|\{\{?|\(\[|>\s*)(.+?)(?:\]\]?|\]|\)\)?|\}\}?|\)\]|\])$/);
    if (labelMatch) {
      const id = labelMatch[1];
      const label = labelMatch[2].replace(/^["']|["']$/g, '').trim() || id;
      nodeIds.add(id);
      nodeLabels.set(id, label);
      return id;
    }
    const clean = t.replace(/^["']|["']$/g, '').trim();
    if (clean) nodeIds.add(clean);
    return clean;
  };

  for (let idx = 1; idx < lines.length; idx += 1) {
    const ln = lines[idx];
    if (/^(?:subgraph|end|style|classDef|class|linkStyle|direction)\b/i.test(ln)) continue;

    const arrowMatch = ln.match(/^(.+?)\s*(<-->|-.->|==>|-->|-->>|->>|->)\s*(?:\|([^|]+)\|\s*)?(.+)$/);
    if (arrowMatch) {
      const fromId = registerNodeToken(arrowMatch[1]);
      const arrow = arrowMatch[2];
      let label = (arrowMatch[3] || '').trim();
      let rawTo = arrowMatch[4].trim();
      if (!label && (arrow === '->>' || arrow === '-->>' || arrow === '->') && !/[[\]({}]/.test(rawTo)) {
        const colonIdx = rawTo.indexOf(':');
        if (colonIdx > 0) {
          label = rawTo.slice(colonIdx + 1).trim();
          rawTo = rawTo.slice(0, colonIdx).trim();
        }
      }
      const toId = registerNodeToken(rawTo);
      if (fromId && toId) rawEdges.push({ fromId, toId, label });
      continue;
    }

    const participantMatch = ln.match(/^(?:participant|actor)\s+([A-Za-z0-9_.-]+)(?:\s+as\s+(.+))?$/i);
    if (participantMatch) {
      const id = participantMatch[1].trim();
      nodeIds.add(id);
      if (participantMatch[2]) nodeLabels.set(id, participantMatch[2].trim());
      continue;
    }

    if (/^[A-Za-z0-9_.-]+\s*(?:\[|\(|\{).+(?:\]|\)|\})$/.test(ln)) {
      registerNodeToken(ln);
    }
  }

  return {
    diagramType,
    nodeCount: nodeIds.size,
    edgeCount: rawEdges.length,
    edges: rawEdges.slice(0, 8).map((e) => ({
      from: nodeLabels.get(e.fromId) || e.fromId,
      to: nodeLabels.get(e.toId) || e.toId,
      label: e.label,
    })),
  };
};

export function createFormattedTextRenderer({
  handleZoomImage,
  handleOpenFilePreview,
  handleCopyCode,
  copiedKey = null,
} = {}) {
  const safeCopiedKey = typeof copiedKey === 'string' && copiedKey.length > 0 ? copiedKey : null;

  const renderCopyButton = (content, codeKey, idleLabel, title) => {
    const isCopied = safeCopiedKey !== null && safeCopiedKey === codeKey;
    return (
      <button
        type="button"
        onClick={() => typeof handleCopyCode === 'function' && handleCopyCode(content, codeKey)}
        style={{
          background: '#121c17',
          color: isCopied ? '#34d399' : '#cbd5e1',
          border: '1px solid #1f3529',
          borderRadius: 4,
          padding: '2px 7px',
          fontSize: 10,
          fontWeight: 600,
          cursor: 'pointer',
          display: 'inline-flex',
          alignItems: 'center',
          gap: 4,
        }}
        title={title}
      >
        {isCopied ? <Check size={10} /> : <Copy size={10} />}
        <span>{isCopied ? 'Copied' : idleLabel}</span>
      </button>
    );
  };

  const renderFormattedText = (text) => {
    if (!text) return null;
    let hadFakeImage = false;
    const cleanedText = String(text).replace(
      /!\[([^\]]*)\]\(([^)]*)\)/g,
      (match, alt, rawUrl) => {
        const candidate = String(rawUrl || '').trim().split(/\s+/)[0] || '';
        const supportedImageUrl = /^(https?:\/\/|data:image\/|\/)/i.test(candidate);
        if (supportedImageUrl && /^https?:\/\//i.test(candidate)) {
          return `[${alt || 'Remote image'}](${candidate})`;
        }
        if (supportedImageUrl) {
          return match;
        }
        hadFakeImage = true;
        return '';
      }
    );
    const normalizedText = hadFakeImage
      ? cleanedText
          .replace(/^[ \t]+$/gm, '')
          .replace(/\n{3,}/g, '\n\n')
          .replace(/^\n+|\n+$/g, '')
      : cleanedText;
    if (!normalizedText) return null;

    const isWorkspaceFileRef = (href) => {
      if (!href) return false;
      if (/^file:\/\//i.test(href)) return true;
      if (/^(?:https?:\/\/|\/)/i.test(href)) return false;
      if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(href) && !/^[a-zA-Z]:[\\/]/.test(href)) return false;
      return /^(?:\.{0,2}\/|[a-zA-Z]:[\\/]|[\w.-]+\/|[\w.-]+\.(?:py|js|jsx|ts|tsx|css|html|json|csv|parquet|sql|md|txt|yaml|yml|mjs)(?:[#:]L?\d+.*)?$)/i.test(href);
    };

    const renderInline = (inlineText, keyPrefix = 'in') => {
      const parts = String(inlineText).split(
        /(!\[[^\]]*\]\([^)]+\)|`[^`\n]+?`|\$\$(?:\\\$|[^$\n])+?\$\$|\*\*[^*\n]+?\*\*|(?<!\\)(?<!\$)(?<!\d)\$(?!\$)(?!\s)(?:\\\$|[^$\n])+?(?<!\s)(?<!\\)\$(?!\$)(?!\d)|\[[^\]]+\]\([^)]+\)|file:\/\/[^\s<>()]+)/g
      );
      return parts.map((part, idx) => {
        if (!part) return null;
        if (part.startsWith('![') && part.endsWith(')')) {
          const m = part.match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
          if (m) {
            const imgSrc = m[2].trim().split(/\s+/)[0] || '';
            if (/^(data:image\/|\/)/i.test(imgSrc)) {
              return (
                <img
                  key={`${keyPrefix}-img-${idx}`}
                  src={imgSrc}
                  alt={m[1] || 'Chart'}
                  onClick={() => typeof handleZoomImage === 'function' && handleZoomImage(imgSrc)}
                  style={{ maxWidth: '100%', borderRadius: 6, marginTop: 4, cursor: 'zoom-in', display: 'block' }}
                />
              );
            }
          }
          return part;
        }
        if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
          const codeVal = part.slice(1, -1);
          if (isWorkspaceFileRef(codeVal)) {
            return (
              <a
                key={`${keyPrefix}-fc-${idx}`}
                href={`file:///${codeVal.replace(/^\/+/, '')}`}
                onClick={(e) => {
                  e.preventDefault();
                  if (typeof handleOpenFilePreview === 'function') handleOpenFilePreview(codeVal);
                }}
                title={`Preview workspace file: ${codeVal}`}
                style={{
                  background: 'rgba(56, 189, 248, 0.12)',
                  color: '#7dd3fc',
                  padding: '1px 5px',
                  borderRadius: 4,
                  fontSize: '0.9em',
                  fontFamily: 'var(--font-mono)',
                  textDecoration: 'underline',
                  textDecorationColor: 'rgba(125, 211, 252, 0.45)',
                  cursor: 'pointer'
                }}
              >
                {codeVal}
              </a>
            );
          }
          return (
            <code
              key={`${keyPrefix}-c-${idx}`}
              style={CODE_BADGE_STYLE}
            >
              {codeVal}
            </code>
          );
        }
        if (
          (part.startsWith('$$') && part.endsWith('$$') && part.length > 4) ||
          (part.startsWith('$') && part.endsWith('$') && part.length > 2)
        ) {
          return renderInlineMathNode(part, `${keyPrefix}-math-${idx}`);
        }
        if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
          return (
            <strong key={`${keyPrefix}-b-${idx}`} style={{ color: '#34d399', fontWeight: 700 }}>
              {renderTextWithMath(part.slice(2, -2), `${keyPrefix}-bm-${idx}`)}
            </strong>
          );
        }
        if (part.startsWith('[') && part.endsWith(')')) {
          const linkMatch = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
          if (linkMatch) {
            const label = linkMatch[1];
            const rawHref = linkMatch[2].trim();
            if (/^(https?:\/\/)/i.test(rawHref)) {
              return (
                <a
                  key={`${keyPrefix}-ext-${idx}`}
                  href={rawHref}
                  target="_blank"
                  rel="noopener noreferrer"
                  style={{
                    color: '#38bdf8',
                    textDecoration: 'underline',
                    textDecorationColor: 'rgba(56, 189, 248, 0.45)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 3
                  }}
                >
                  <span>{label}</span>
                  <ExternalLink size={10} />
                </a>
              );
            }
            if (/^file:\/\//i.test(rawHref) || isWorkspaceFileRef(rawHref) || rawHref.startsWith('/')) {
              const previewPath = toCopyableFilePath(rawHref);
              return (
                <a
                  key={`${keyPrefix}-file-${idx}`}
                  href={/^file:\/\//i.test(rawHref) ? rawHref : `#${encodeURIComponent(rawHref)}`}
                  onClick={(e) => {
                    e.preventDefault();
                    if (typeof handleOpenFilePreview === 'function') handleOpenFilePreview(rawHref);
                  }}
                  title={`Preview file: ${previewPath}`}
                  style={{
                    color: '#7dd3fc',
                    textDecoration: 'underline',
                    textDecorationColor: 'rgba(125, 211, 252, 0.5)',
                    cursor: 'pointer',
                    fontWeight: 500
                  }}
                >
                  {label}
                </a>
              );
            }
            return part;
          }
        }
        if (/^file:\/\//i.test(part)) {
          const trailingPunctMatch = part.match(/^(file:\/\/[^\s<>()]+?)([.,;:!?]+)$/);
          const rawUrl = trailingPunctMatch ? trailingPunctMatch[1] : part;
          const trailing = trailingPunctMatch ? trailingPunctMatch[2] : '';
          const previewPath = toCopyableFilePath(rawUrl);
          return (
            <span key={`${keyPrefix}-bare-${idx}`}>
              <a
                href={rawUrl}
                onClick={(e) => {
                  e.preventDefault();
                  if (typeof handleOpenFilePreview === 'function') handleOpenFilePreview(rawUrl);
                }}
                title={`Preview file: ${previewPath}`}
                style={{
                  color: '#7dd3fc',
                  textDecoration: 'underline',
                  textDecorationColor: 'rgba(125, 211, 252, 0.5)',
                  cursor: 'pointer'
                }}
              >
                {rawUrl}
              </a>
              {trailing}
            </span>
          );
        }
        return part;
      });
    };

    const lines = normalizedText.split(/\r?\n/);
    const blocks = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      const fenceMatch = line.match(/^\s*```([^\n`]*)$/);
      if (fenceMatch) {
        const lang = (fenceMatch[1] || '').trim().split(/\s+/)[0] || '';
        const codeLines = [];
        i += 1;
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length && /^\s*```\s*$/.test(lines[i])) {
          i += 1;
        }
        blocks.push({ type: 'code', lang, content: codeLines.join('\n') });
        continue;
      }

      if (!line.trim()) {
        i += 1;
        continue;
      }

      const mathBlock = matchDisplayMathBlock(lines, i);
      if (mathBlock) {
        blocks.push({ type: 'math', content: mathBlock.content, raw: mathBlock.raw });
        i = mathBlock.nextIdx;
        continue;
      }

      if (/^\s*(?:---|\*\*\*|___)\s*$/.test(line)) {
        blocks.push({ type: 'hr' });
        i += 1;
        continue;
      }

      const headingMatch = line.match(/^\s*(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        blocks.push({ type: 'heading', level: headingMatch[1].length, text: headingMatch[2] });
        i += 1;
        continue;
      }

      const tableBlock = matchTableBlock(lines, i);
      if (tableBlock) {
        blocks.push({ type: 'table', headers: tableBlock.headers, alignments: tableBlock.alignments, rows: tableBlock.rows });
        i = tableBlock.nextIdx;
        continue;
      }

      if (/^\s*>\s?/.test(line)) {
        const quoteLines = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          quoteLines.push(lines[i].replace(/^\s*>\s?/, ''));
          i += 1;
        }
        blocks.push({ type: 'quote', lines: quoteLines });
        continue;
      }

      if (/^\s*[-*•]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*[-*•]\s+/, ''));
          i += 1;
        }
        blocks.push({ type: 'ul', items });
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
          i += 1;
        }
        blocks.push({ type: 'ol', items });
        continue;
      }

      const pLines = [];
      while (
        i < lines.length &&
        !isBlockBoundaryLine(lines[i]) &&
        !matchDisplayMathBlock(lines, i) &&
        !matchTableBlock(lines, i)
      ) {
        pLines.push(lines[i]);
        i += 1;
      }
      if (pLines.length > 0) {
        blocks.push({ type: 'p', lines: pLines });
      }
    }

    return blocks.map((blk, bIdx) => {
      if (blk.type === 'code') {
        const codeKey = `md-code-${bIdx}-${blk.lang || 'text'}-${blk.content.length}-${blk.content.slice(0, 12)}`;
        if (blk.lang.toLowerCase() === 'mermaid') {
          const summary = summarizeMermaidSource(blk.content);
          return (
            <div
              key={codeKey}
              className="dp-mermaid-card"
              style={{
                margin: '8px 0',
                background: '#050806',
                border: '1px solid #1a2921',
                borderRadius: 8,
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 8,
                  padding: '5px 10px',
                  background: '#0a0e0c',
                  borderBottom: '1px solid #16241c',
                  fontSize: 10,
                  fontFamily: 'var(--font-mono)',
                  color: '#6ee7b7',
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontWeight: 700, letterSpacing: '0.03em' }}>
                  <GitBranch size={11} />
                  <span>Diagram (mermaid)</span>
                  {(summary.nodeCount > 0 || summary.edgeCount > 0) && (
                    <span style={{ color: '#94a3b8', fontWeight: 500 }}>
                      · {summary.diagramType} ({summary.nodeCount} {summary.nodeCount === 1 ? 'node' : 'nodes'}, {summary.edgeCount} {summary.edgeCount === 1 ? 'edge' : 'edges'})
                    </span>
                  )}
                </span>
                {renderCopyButton(blk.content, codeKey, 'Copy Source', 'Copy diagram source')}
              </div>
              {summary.edges.length > 0 && (
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    gap: 5,
                    padding: '7px 10px',
                    borderBottom: '1px solid #16241c',
                    background: 'rgba(13, 21, 17, 0.45)',
                  }}
                >
                  {summary.edges.map((edge, eIdx) => (
                    <span
                      key={`${codeKey}-e-${eIdx}`}
                      style={{
                        fontSize: 10.5,
                        fontFamily: 'var(--font-mono)',
                        color: '#cbd5e1',
                        background: '#0d1511',
                        border: '1px solid #1f3529',
                        borderRadius: 4,
                        padding: '2px 6px',
                      }}
                    >
                      {edge.from} → {edge.to}{edge.label ? ` (${edge.label})` : ''}
                    </span>
                  ))}
                </div>
              )}
              <pre
                className="dark-scrollbar"
                style={{
                  margin: 0,
                  padding: '9px 11px',
                  fontSize: 11.5,
                  lineHeight: 1.5,
                  fontFamily: 'var(--font-mono)',
                  color: '#e2e8f0',
                  overflowX: 'auto',
                  whiteSpace: 'pre',
                }}
              >
                <code>{blk.content}</code>
              </pre>
            </div>
          );
        }

        return (
          <div
            key={codeKey}
            style={{
              margin: '8px 0',
              background: '#050806',
              border: '1px solid #1a2921',
              borderRadius: 8,
              overflow: 'hidden'
            }}
          >
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                padding: '4px 10px',
                background: '#0a0e0c',
                borderBottom: '1px solid #16241c',
                fontSize: 10,
                fontFamily: 'var(--font-mono)',
                color: '#6ee7b7'
              }}
            >
              <span style={{ textTransform: 'lowercase', fontWeight: 700, letterSpacing: '0.03em' }}>
                {blk.lang || 'code'}
              </span>
              {renderCopyButton(blk.content, codeKey, 'Copy', 'Copy code block')}
            </div>
            <pre
              className="dark-scrollbar"
              style={{
                margin: 0,
                padding: '9px 11px',
                fontSize: 11.5,
                lineHeight: 1.5,
                fontFamily: 'var(--font-mono)',
                color: '#e2e8f0',
                overflowX: 'auto',
                whiteSpace: 'pre'
              }}
            >
              <code>{blk.content}</code>
            </pre>
          </div>
        );
      }
      if (blk.type === 'math') {
        const html = renderMathHtml(blk.content, true);
        if (!html) {
          return (
            <div
              key={`md-math-${bIdx}`}
              className="dp-math-block dark-scrollbar"
              style={{
                margin: '8px 0',
                padding: '8px 12px',
                background: '#050806',
                border: '1px solid #1a2921',
                borderRadius: 8,
                overflowX: 'auto',
                color: '#6ee7b7',
              }}
            >
              <code style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}>
                {blk.content || blk.raw}
              </code>
            </div>
          );
        }
        return (
          <div
            key={`md-math-${bIdx}`}
            className="dp-math-block dark-scrollbar"
            style={{
              margin: '8px 0',
              padding: '8px 12px',
              background: '#050806',
              border: '1px solid #1a2921',
              borderRadius: 8,
              overflowX: 'auto',
              overflowY: 'hidden',
              color: '#f8fafc',
            }}
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      }
      if (blk.type === 'table') {
        return (
          <div
            key={`md-tbl-${bIdx}`}
            className="dark-scrollbar"
            style={{
              margin: '8px 0',
              overflowX: 'auto',
              background: '#050806',
              border: '1px solid #1a2921',
              borderRadius: 8,
            }}
          >
            <table
              style={{
                width: '100%',
                borderCollapse: 'collapse',
                fontSize: 12,
                lineHeight: 1.45,
                color: '#e2e8f0',
              }}
            >
              <thead>
                <tr style={{ background: '#0a0e0c', borderBottom: '1px solid #1a2921' }}>
                  {blk.headers.map((header, hIdx) => (
                    <th
                      key={`th-${hIdx}`}
                      style={{
                        padding: '7px 10px',
                        textAlign: blk.alignments[hIdx] || 'left',
                        fontWeight: 700,
                        color: '#6ee7b7',
                        borderRight: hIdx < blk.headers.length - 1 ? '1px solid #16241c' : 'none',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {renderInline(header, `tbl-${bIdx}-h-${hIdx}`)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {blk.rows.map((row, rIdx) => (
                  <tr
                    key={`tr-${rIdx}`}
                    style={{
                      background: rIdx % 2 === 1 ? 'rgba(13, 21, 17, 0.55)' : 'transparent',
                      borderBottom: rIdx < blk.rows.length - 1 ? '1px solid #16241c' : 'none',
                    }}
                  >
                    {row.map((cell, cIdx) => (
                      <td
                        key={`td-${cIdx}`}
                        style={{
                          padding: '6px 10px',
                          textAlign: blk.alignments[cIdx] || 'left',
                          borderRight: cIdx < row.length - 1 ? '1px solid #16241c' : 'none',
                          verticalAlign: 'top',
                        }}
                      >
                        {renderInline(cell, `tbl-${bIdx}-r-${rIdx}-c-${cIdx}`)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      }
      if (blk.type === 'hr') {
        return <hr key={`md-hr-${bIdx}`} style={{ border: 'none', borderTop: '1px solid #1a2921', margin: '8px 0' }} />;
      }
      if (blk.type === 'heading') {
        const fontSize = blk.level === 1 ? 15 : blk.level === 2 ? 14 : 13;
        return (
          <div
            key={`md-h-${bIdx}`}
            style={{
              fontSize,
              fontWeight: 700,
              color: '#f8fafc',
              margin: bIdx === 0 ? '0 0 4px 0' : '10px 0 4px 0',
              lineHeight: 1.35
            }}
          >
            {renderInline(blk.text, `h-${bIdx}`)}
          </div>
        );
      }
      if (blk.type === 'quote') {
        return (
          <blockquote
            key={`md-q-${bIdx}`}
            style={{
              margin: '6px 0',
              padding: '3px 10px',
              borderLeft: '2px solid rgba(52, 211, 153, 0.5)',
              color: '#94a3b8',
              background: 'rgba(13, 21, 17, 0.45)',
              borderRadius: '0 6px 6px 0'
            }}
          >
            {blk.lines.map((ql, qIdx) => (
              <div key={`ql-${qIdx}`}>{renderInline(ql, `q-${bIdx}-${qIdx}`)}</div>
            ))}
          </blockquote>
        );
      }
      if (blk.type === 'ul') {
        return (
          <ul
            key={`md-ul-${bIdx}`}
            style={{
              margin: '4px 0 6px 0',
              paddingLeft: 18,
              display: 'flex',
              flexDirection: 'column',
              gap: 3
            }}
          >
            {blk.items.map((item, itIdx) => (
              <li key={`li-${itIdx}`} style={{ lineHeight: 1.55 }}>
                {renderInline(item, `ul-${bIdx}-${itIdx}`)}
              </li>
            ))}
          </ul>
        );
      }
      if (blk.type === 'ol') {
        return (
          <ol
            key={`md-ol-${bIdx}`}
            style={{
              margin: '4px 0 6px 0',
              paddingLeft: 20,
              display: 'flex',
              flexDirection: 'column',
              gap: 3
            }}
          >
            {blk.items.map((item, itIdx) => (
              <li key={`oli-${itIdx}`} style={{ lineHeight: 1.55 }}>
                {renderInline(item, `ol-${bIdx}-${itIdx}`)}
              </li>
            ))}
          </ol>
        );
      }
      return (
        <div
          key={`md-p-${bIdx}`}
          style={{
            margin: blocks.length === 1 ? 0 : '4px 0',
            lineHeight: 1.6,
            wordBreak: 'break-word'
          }}
        >
          {blk.lines.map((pLine, pIdx) => (
            <span key={`pl-${pIdx}`}>
              {pIdx > 0 && <br />}
              {renderInline(pLine, `p-${bIdx}-${pIdx}`)}
            </span>
          ))}
        </div>
      );
    });
  };
  return renderFormattedText;
}
