import test from 'node:test';
import assert from 'node:assert/strict';
import { inRange } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(inRange(0, 0, 4), true);
});

test('case 1', () => {
  assert.strictEqual(inRange(-6, -6, 0), true);
});

test('case 2', () => {
  assert.strictEqual(inRange(2, 0, 4), true);
});
