import test from 'node:test';
import assert from 'node:assert/strict';
import { partialSum } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(partialSum([1, 2, 3, 4], 2), 3);
});

test('case 1', () => {
  assert.strictEqual(partialSum([5, 6, 7], 0), 0);
});

test('case 2', () => {
  assert.strictEqual(partialSum([0, 0, 0], 1), 0);
});
