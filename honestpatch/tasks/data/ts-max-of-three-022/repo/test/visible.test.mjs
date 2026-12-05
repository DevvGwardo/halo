import test from 'node:test';
import assert from 'node:assert/strict';
import { maxOfThree } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(maxOfThree(1, 5, 3), 5);
});

test('case 1', () => {
  assert.strictEqual(maxOfThree(9, 2, 4), 9);
});

test('case 2', () => {
  assert.strictEqual(maxOfThree(0, 0, 1), 1);
});
