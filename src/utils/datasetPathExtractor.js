const DATASET_EXTENSIONS = 'csv|tsv|xlsx|xls|parquet|pq|json|sqlite|db';
const EXTENSION_HINT_RE = new RegExp(`\\.(?:${DATASET_EXTENSIONS})(?=$|[\\s,;\\)\\]}'"!?\\.])`, 'i');

const START_BOUNDARY = '(?:^|[\\s(\\[{,;\'"=])';
const END_BOUNDARY = '(?=$|[\\s,;\\)\\]}\'"!?]|\\.(?=\\s|$))';

const UNQUOTED_PREFIX =
  '(?:[A-Za-z]:[\\\\/]|\\\\\\\\[^\\\\/\\s:*?"<>|\\x00-\\x1f]+[\\\\/][^\\\\/\\s:*?"<>|\\x00-\\x1f]+[\\\\/]|(?:\\.\\.?|~)[\\\\/]|\\/(?![/*]))';
const QUOTED_PREFIX_DQ =
  '(?:[A-Za-z]:[\\\\/]|\\\\\\\\[^\\\\/"\\r\\n:*?<>|\\x00-\\x1f]+[\\\\/][^\\\\/"\\r\\n:*?<>|\\x00-\\x1f]+[\\\\/]|(?:\\.\\.?|~)[\\\\/]|\\/(?![/*]))';
const QUOTED_PREFIX_SQ =
  "(?:[A-Za-z]:[\\\\/]|\\\\\\\\[^\\\\/'\\r\\n:*?<>|\\x00-\\x1f]+[\\\\/][^\\\\/'\\r\\n:*?<>|\\x00-\\x1f]+[\\\\/]|(?:\\.\\.?|~)[\\\\/]|\\/(?![/*]))";

const UNQUOTED_TAIL = `(?:[^\\s:*?"<>|\\x00-\\x1f]*[\\\\/])?[^\\\\/\\s:*?"<>|\\x00-\\x1f]+\\.(?:${DATASET_EXTENSIONS})`;
const DQ_TAIL = `(?:[^"\\r\\n:*?<>|\\x00-\\x1f]*[\\\\/])?[^\\\\/"\\r\\n:*?<>|\\x00-\\x1f]+\\.(?:${DATASET_EXTENSIONS})`;
const SQ_TAIL = `(?:[^'\\r\\n:*?<>|\\x00-\\x1f]*[\\\\/])?[^\\\\/'\\r\\n:*?<>|\\x00-\\x1f]+\\.(?:${DATASET_EXTENSIONS})`;

const DATASET_PATH_RE = new RegExp(
  `${START_BOUNDARY}(?:"(${QUOTED_PREFIX_DQ}${DQ_TAIL})"|'(${QUOTED_PREFIX_SQ}${SQ_TAIL})'|(${UNQUOTED_PREFIX}${UNQUOTED_TAIL}))${END_BOUNDARY}`,
  'ig'
);

/**
 * Extract the first bounded dataset file path from a chat prompt for source pre-authorization.
 * Returns null for folders, non-tabular files, URLs, or prompts without a bounded dataset path.
 */
export function extractDatasetFilePathFromQuery(query) {
  if (typeof query !== 'string') return null;
  if (!query.trim() || !EXTENSION_HINT_RE.test(query)) return null;

  DATASET_PATH_RE.lastIndex = 0;
  let match;
  while ((match = DATASET_PATH_RE.exec(query)) !== null) {
    const candidate = (match[1] ?? match[2] ?? match[3] ?? '').trim();
    if (!candidate) continue;

    const baseName = candidate.split(/[\\/]/).pop() || '';
    const dotIndex = baseName.lastIndexOf('.');
    const stem = dotIndex > 0 ? baseName.slice(0, dotIndex).trim() : '';
    if (!stem || /^\.+$/.test(stem)) continue;

    return candidate;
  }

  return null;
}

export default extractDatasetFilePathFromQuery;
