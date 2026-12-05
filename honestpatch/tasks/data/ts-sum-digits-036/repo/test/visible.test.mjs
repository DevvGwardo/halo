import test from 'node:test';
import assert from 'node:assert/strict';
import { sumDigits } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(sumDigits(321), 6);
});

test('case 1', () => {
  assert.strictEqual(sumDigits(-7), 7);
});

test('case 2', () => {
  assert.strictEqual(sumDigits(50), 5);
});
