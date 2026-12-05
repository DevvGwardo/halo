import test from 'node:test';
import assert from 'node:assert/strict';
import { median } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(median([7, 5, 6]), 6);
});

test('case 1', () => {
  assert.strictEqual(median([2, 0, 1]), 1);
});

test('case 2', () => {
  assert.strictEqual(median([30, 10, 20]), 20);
});
