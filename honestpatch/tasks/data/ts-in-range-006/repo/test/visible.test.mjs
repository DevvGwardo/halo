import test from 'node:test';
import assert from 'node:assert/strict';
import { inRange } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(inRange(5, 5, 10), true);
});

test('case 1', () => {
  assert.strictEqual(inRange(0, 5, 10), false);
});

test('case 2', () => {
  assert.strictEqual(inRange(7, 5, 10), true);
});
