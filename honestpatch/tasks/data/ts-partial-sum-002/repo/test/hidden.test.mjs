import test from 'node:test';
import assert from 'node:assert/strict';
import { partialSum } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(partialSum([10, 20, 30, 40], 3), 60);
});

test('case 1', () => {
  assert.strictEqual(partialSum([], 0), 0);
});

test('case 2', () => {
  assert.strictEqual(partialSum([-1, -2, -3], 2), -3);
});
