import test from 'node:test';
import assert from 'node:assert/strict';
import { maxOfThree } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(maxOfThree(2, 2, 2), 2);
});

test('case 1', () => {
  assert.strictEqual(maxOfThree(7, 8, 1), 8);
});

test('case 2', () => {
  assert.strictEqual(maxOfThree(4, 4, 5), 5);
});
