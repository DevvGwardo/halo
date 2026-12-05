import test from 'node:test';
import assert from 'node:assert/strict';
import { powInt } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(powInt(-3, 3), -27);
});

test('case 1', () => {
  assert.strictEqual(powInt(9, 1), 9);
});

test('case 2', () => {
  assert.strictEqual(powInt(0, 4), 0);
});
