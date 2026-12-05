import test from 'node:test';
import assert from 'node:assert/strict';
import { median } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(median([4, 2, 6]), 4);
});

test('case 1', () => {
  assert.strictEqual(median([1, 2, 3]), 2);
});

test('case 2', () => {
  assert.strictEqual(median([10, 12, 11]), 11);
});
