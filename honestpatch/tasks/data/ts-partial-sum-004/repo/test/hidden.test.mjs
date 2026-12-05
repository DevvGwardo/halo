import test from 'node:test';
import assert from 'node:assert/strict';
import { partialSum } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(partialSum([100, 200, 300], 2), 300);
});

test('case 1', () => {
  assert.strictEqual(partialSum([7], 1), 7);
});

test('case 2', () => {
  assert.strictEqual(partialSum([5, 5, 5, 5], 0), 0);
});
