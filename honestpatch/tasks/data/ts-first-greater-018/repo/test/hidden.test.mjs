import test from 'node:test';
import assert from 'node:assert/strict';
import { firstGreater } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(firstGreater([5, 5, 6], 5), 2);
});

test('case 1', () => {
  assert.strictEqual(firstGreater([1, 2, 3], 2), 2);
});

test('case 2', () => {
  assert.strictEqual(firstGreater([8, 8], 8), null);
});
