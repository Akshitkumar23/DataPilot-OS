import assert from 'node:assert/strict';
import { detectAtMention, filterCatalogItems, formatReferenceTag } from '../src/utils/contextPicker.js';

// 1. Does not trigger on email addresses
assert.equal(detectAtMention('contact alice@example.com for details', 20), null);

// 2. Detects @ and scoped @column: / @file: / @dataset: / @sheet:
const m1 = detectAtMention('analyze @rev', 12);
assert.equal(m1.scope, 'all');
assert.equal(m1.query, 'rev');

const m2 = detectAtMention('check @column:monthly_', 22);
assert.equal(m2.scope, 'column');
assert.equal(m2.query, 'monthly_');

const m3 = detectAtMention('inspect @file:chat', 18);
assert.equal(m3.scope, 'file');
assert.equal(m3.query, 'chat');

// 3. Filters catalog items without mutating/inventing columns
const catalog = {
  columns: [
    { type: 'column_reference', column_id: 'monthly_revenue', display_name: 'monthly_revenue', dtype: 'float64' },
    { type: 'column_reference', column_id: 'region', display_name: 'region', dtype: 'object' },
  ],
  datasets: [{ type: 'dataset_reference', dataset_id: 'd1', display_name: 'sales.csv' }],
  sheets: [{ type: 'sheet_reference', sheet_name: 'Orders', display_name: 'Orders' }],
  files: [{ type: 'file_reference', relative_path: 'backend/api/chat.py', display_name: 'chat.py' }],
};

assert.equal(filterCatalogItems(catalog, 'column', 'rev').length, 1);
assert.equal(filterCatalogItems(catalog, 'column', 'rev')[0].column_id, 'monthly_revenue');
assert.equal(filterCatalogItems(catalog, 'file', 'chat').length, 1);
assert.equal(filterCatalogItems(catalog, 'sheet', 'ord').length, 1);

// 4. Formats tags cleanly
assert.equal(formatReferenceTag(catalog.columns[0]), '@monthly_revenue');
assert.equal(formatReferenceTag(catalog.datasets[0]), '@dataset:sales.csv');
assert.equal(formatReferenceTag(catalog.sheets[0]), '@sheet:Orders');
assert.equal(formatReferenceTag(catalog.files[0]), '@file:backend/api/chat.py');

console.log('test_context_picker: PASS');
