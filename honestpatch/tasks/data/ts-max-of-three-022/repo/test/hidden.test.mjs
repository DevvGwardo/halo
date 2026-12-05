import test from 'node:test';
import assert from 'node:assert/strict';
import { maxOfThree } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(maxOfThree(3, 3, 7), 7);
});

test('case 1', () => {
  assert.strictEqual(maxOfThree(0, -1, -2), 0);
});

test('case 2', () => {
  assert.strictEqual(maxOfThree(-5, -2, -9), -2);
});
