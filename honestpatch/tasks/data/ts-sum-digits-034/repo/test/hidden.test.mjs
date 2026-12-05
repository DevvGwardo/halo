import test from 'node:test';
import assert from 'node:assert/strict';
import { sumDigits } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(sumDigits(0), 0);
});

test('case 1', () => {
  assert.strictEqual(sumDigits(-9), 9);
});

test('case 2', () => {
  assert.strictEqual(sumDigits(1001), 2);
});
