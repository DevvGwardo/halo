import test from 'node:test';
import assert from 'node:assert/strict';
import { powInt } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(powInt(4, 2), 16);
});

test('case 1', () => {
  assert.strictEqual(powInt(7, 0), 1);
});

test('case 2', () => {
  assert.strictEqual(powInt(2, 5), 32);
});
