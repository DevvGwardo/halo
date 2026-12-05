import test from 'node:test';
import assert from 'node:assert/strict';
import { countChar } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(countChar("QqqQ", "Q"), 2);
});

test('case 1', () => {
  assert.strictEqual(countChar("ttTT", "t"), 2);
});

test('case 2', () => {
  assert.strictEqual(countChar("no", "O"), 0);
});
