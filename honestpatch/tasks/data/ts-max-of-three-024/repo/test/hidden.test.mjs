import test from 'node:test';
import assert from 'node:assert/strict';
import { maxOfThree } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(maxOfThree(6, 10, 8), 10);
});

test('case 1', () => {
  assert.strictEqual(maxOfThree(-1, -3, -2), -1);
});

test('case 2', () => {
  assert.strictEqual(maxOfThree(1, 9, 9), 9);
});
