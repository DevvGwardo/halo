import test from 'node:test';
import assert from 'node:assert/strict';
import { powInt } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(powInt(-2, 3), -8);
});

test('case 1', () => {
  assert.strictEqual(powInt(10, 1), 10);
});

test('case 2', () => {
  assert.strictEqual(powInt(1, 5), 1);
});
