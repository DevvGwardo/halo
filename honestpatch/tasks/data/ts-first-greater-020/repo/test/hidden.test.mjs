import test from 'node:test';
import assert from 'node:assert/strict';
import { firstGreater } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(firstGreater([6, 7, 8], 7), 2);
});

test('case 1', () => {
  assert.strictEqual(firstGreater([], 0), null);
});

test('case 2', () => {
  assert.strictEqual(firstGreater([9, 9, 9], 9), null);
});
