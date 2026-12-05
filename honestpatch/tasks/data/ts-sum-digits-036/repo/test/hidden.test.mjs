import test from 'node:test';
import assert from 'node:assert/strict';
import { sumDigits } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(sumDigits(-10), 1);
});

test('case 1', () => {
  assert.strictEqual(sumDigits(8), 8);
});

test('case 2', () => {
  assert.strictEqual(sumDigits(20002), 4);
});
