import test from 'node:test';
import assert from 'node:assert/strict';
import { median } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(median([3, 1, 2]), 2);
});

test('case 1', () => {
  assert.strictEqual(median([5, 9, 7]), 7);
});

test('case 2', () => {
  assert.strictEqual(median([0, 0, 2]), 0);
});
