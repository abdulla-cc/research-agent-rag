// Run with: node --test tests/
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { parse, parseInline } from '../src/static/markdown.js';

const text = (n) => (typeof n === 'string' ? n : n.cite !== undefined ? `<${n.cite}>` : n.children.map(text).join(''));
const tags = (md) => parse(md).map((b) => b.tag);

test('inline styles and citations', () => {
  assert.deepEqual(parseInline('a **b** [Source 2].'),
    ['a ', { tag: 'strong', children: ['b'] }, '\u00a0', { cite: 2 }, '.']);
  assert.deepEqual(parseInline('2 * 3 * 4'), ['2 * 3 * 4']);
});

test('HTML stays text and links lose their target', () => {
  assert.deepEqual(parseInline('<img src=x onerror=alert(1)>'), ['<img src=x onerror=alert(1)>']);
  assert.deepEqual(parseInline('[click](javascript:alert)'), ['click']);
});

test('tables keep every cell, even in ragged rows', () => {
  const [table] = parse('| A | B |\n|---|---|\n| 1 | 2 |\n| 3 |\n| 4 | 5 | 6 |');
  const rows = table.children[1].children.map((r) => r.children.map(text));
  assert.deepEqual(rows, [['1', '2'], ['3', ''], ['4', '5 6']]);
});

test('blocks are separated correctly', () => {
  assert.deepEqual(tags('## H\npara\n- a\n- b\n\n1. x\n2. y\n\n```\n| c |\n```'), ['h3', 'p', 'ul', 'ol', 'pre']);
  assert.deepEqual(tags('intro\n| A | B |\n|---|---|\n| 1 | 2 |\nafter'), ['p', 'table', 'p']);
});

test('nested and blank-separated lists', () => {
  const [list, ...others] = parse('- a\n  - b\n  - c\n\n- d');
  assert.equal(others.length, 0);
  assert.equal(list.children.length, 2);
  assert.equal(list.children[0].children[1].children.length, 2);
});

test('odd input always terminates', () => {
  for (const md of ['', '```', '|', '>', '- ', '**', '   - x\n- y', '|-|\n|-|']) parse(md);
});
