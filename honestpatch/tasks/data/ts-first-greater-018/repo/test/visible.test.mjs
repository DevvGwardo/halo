import test from 'node:test';
import assert from 'node:assert/strict';
import { firstGreater } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(firstGreater([1, 3, 5], 3), 2);
});

test('case 1', () => {
  assert.strictEqual(firstGreater([2, 4], 10), null);
});

test('case 2', () => {
  assert.strictEqual(firstGreater([7], 0), 0);
});
