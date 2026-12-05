import test from 'node:test';
import assert from 'node:assert/strict';
import { firstGreater } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(firstGreater([10, 20, 30], 20), 2);
});

test('case 1', () => {
  assert.strictEqual(firstGreater([0], 1), null);
});

test('case 2', () => {
  assert.strictEqual(firstGreater([4, 4, 5], 4), 2);
});
