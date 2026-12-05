import test from 'node:test';
import assert from 'node:assert/strict';
import { powInt } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(powInt(2, 3), 8);
});

test('case 1', () => {
  assert.strictEqual(powInt(5, 0), 1);
});

test('case 2', () => {
  assert.strictEqual(powInt(3, 2), 9);
});
