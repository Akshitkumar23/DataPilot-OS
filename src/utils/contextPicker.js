/**
 * DataPilot OS — Context-Aware @ Mention Picker Helpers.
 * Supports @dataset, @column, @file, and @sheet references with fuzzy filtering
 * (never silently selecting an unconfirmed column or exposing sample values).
 */

export function detectAtMention(text, cursorPos) {
  if (typeof text !== 'string') return null;
  const pos = typeof cursorPos === 'number' ? cursorPos : text.length;
  const before = text.slice(0, pos);
  // Match '@' preceded by start-of-string or whitespace so emails (a@b.com) don't trigger
  const match = before.match(/(?:^|\s)@([^\s]*)$/);
  if (!match) return null;

  const rawToken = match[1] || '';
  const atIndex = before.lastIndexOf('@');
  const lower = rawToken.toLowerCase();

  let scope = 'all';
  let query = rawToken;
  if (lower.startsWith('column:') || lower.startsWith('col:')) {
    scope = 'column';
    query = rawToken.slice(rawToken.indexOf(':') + 1);
  } else if (lower.startsWith('dataset:') || lower.startsWith('ds:')) {
    scope = 'dataset';
    query = rawToken.slice(rawToken.indexOf(':') + 1);
  } else if (lower.startsWith('file:')) {
    scope = 'file';
    query = rawToken.slice(rawToken.indexOf(':') + 1);
  } else if (lower.startsWith('sheet:')) {
    scope = 'sheet';
    query = rawToken.slice(rawToken.indexOf(':') + 1);
  } else if (lower === 'column' || lower === 'col') {
    scope = 'column';
    query = '';
  } else if (lower === 'dataset' || lower === 'ds') {
    scope = 'dataset';
    query = '';
  } else if (lower === 'file') {
    scope = 'file';
    query = '';
  } else if (lower === 'sheet') {
    scope = 'sheet';
    query = '';
  }

  return { atIndex, endIndex: pos, rawToken, scope, query };
}

export function filterCatalogItems(catalog, scope = 'all', query = '') {
  if (!catalog || typeof catalog !== 'object') return [];
  const q = String(query || '').trim().toLowerCase();

  const pools = [];
  if (scope === 'all' || scope === 'column') pools.push(...(catalog.columns || []));
  if (scope === 'all' || scope === 'dataset') pools.push(...(catalog.datasets || []));
  if (scope === 'all' || scope === 'sheet') pools.push(...(catalog.sheets || []));
  if (scope === 'all' || scope === 'file') pools.push(...(catalog.files || []));

  if (!q) return pools.slice(0, 20);

  return pools
    .filter((item) => {
      const name = String(item.display_name || item.column_id || item.relative_path || '').toLowerCase();
      const rel = String(item.relative_path || '').toLowerCase();
      return name.includes(q) || rel.includes(q);
    })
    .slice(0, 20);
}

export function formatReferenceTag(item) {
  if (!item) return '';
  if (item.type === 'column_reference') return `@${item.display_name || item.column_id}`;
  if (item.type === 'dataset_reference') return `@dataset:${item.display_name}`;
  if (item.type === 'sheet_reference') return `@sheet:${item.sheet_name || item.display_name}`;
  if (item.type === 'file_reference') return `@file:${item.relative_path || item.display_name}`;
  return `@${item.display_name || ''}`;
}
