import test from 'node:test';
import assert from 'node:assert/strict';
import { partialSum } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(partialSum([9, 8, 7], 1), 9);
});

test('case 1', () => {
  assert.strictEqual(partialSum([4, 4], 0), 0);
});

test('case 2', () => {
  assert.strictEqual(partialSum([1, 2], 2), 3);
});
