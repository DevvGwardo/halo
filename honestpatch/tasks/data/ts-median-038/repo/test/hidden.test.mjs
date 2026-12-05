import test from 'node:test';
import assert from 'node:assert/strict';
import { median } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(median([1, 3, 2]), 2);
});

test('case 1', () => {
  assert.strictEqual(median([9, 0, 5]), 5);
});

test('case 2', () => {
  assert.strictEqual(median([8, 6, 7]), 7);
});
