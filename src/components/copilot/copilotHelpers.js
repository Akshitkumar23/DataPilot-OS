export const normalizeImageSrc = (src) => {
  if (!src || typeof src !== 'string') return null;
  if (src.startsWith('data:image') || src.startsWith('http://') || src.startsWith('https://') || src.startsWith('blob:')) {
    return src;
  }
  return `data:image/png;base64,${src}`;
};

export const safeDecodeUriComponent = (val) => {
  try {
    return decodeURIComponent(val);
  } catch {
    return val;
  }
};

export const toCopyableFilePath = (rawUri) => {
  const s = String(rawUri || '').trim();
  if (/^file:\/\/\/[a-zA-Z]:/.test(s)) {
    return safeDecodeUriComponent(s.slice(8));
  }
  if (/^file:\/\//i.test(s)) {
    return safeDecodeUriComponent(s.replace(/^file:\/\//i, ''));
  }
  return s;
};

export const parseFilePreviewTarget = (rawRef) => {
  const normalized = toCopyableFilePath(rawRef);
  let cleanPath = normalized;
  let targetStart = null;
  let targetEnd = null;

  const hashLineMatch = cleanPath.match(/^(.*?)#L?(\d+)(?:-L?(\d+))?$/i);
  if (hashLineMatch && hashLineMatch[1]) {
    cleanPath = hashLineMatch[1];
    targetStart = Number(hashLineMatch[2]);
    targetEnd = hashLineMatch[3] ? Number(hashLineMatch[3]) : targetStart;
  } else {
    const colonLineMatch = cleanPath.match(/^(.+?):(\d+)(?::(\d+))?$/);
    if (colonLineMatch && colonLineMatch[1] && !/^[a-zA-Z]$/.test(colonLineMatch[1])) {
      cleanPath = colonLineMatch[1];
      targetStart = Number(colonLineMatch[2]);
      targetEnd = targetStart;
    }
  }
  return { cleanPath, displayPath: normalized, targetStart, targetEnd };
};

export const groupToolCallsByTurn = (toolCalls) => {
  if (!Array.isArray(toolCalls) || toolCalls.length === 0) return [];
  const groups = [];
  const byKey = new Map();
  toolCalls.forEach((tc, idx) => {
    if (!tc || typeof tc !== 'object') return;
    const rawTurn = tc.turn ?? tc.batch ?? tc.batch_id ?? tc.turn_id ?? null;
    const hasTurn = rawTurn !== null && rawTurn !== undefined && String(rawTurn).trim() !== '';
    const groupKey = hasTurn ? `turn:${String(rawTurn)}` : `single:${idx}`;
    let grp = byKey.get(groupKey);
    if (!grp) {
      grp = {
        key: groupKey,
        turnLabel: hasTurn ? String(rawTurn) : null,
        items: []
      };
      byKey.set(groupKey, grp);
      groups.push(grp);
    }
    grp.items.push({ tc, idx });
  });
  return groups;
};
