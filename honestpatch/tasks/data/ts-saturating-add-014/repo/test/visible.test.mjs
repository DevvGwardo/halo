import test from 'node:test';
import assert from 'node:assert/strict';
import { saturatingAdd } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(saturatingAdd(5, 7), 12);
});

test('case 1', () => {
  assert.strictEqual(saturatingAdd(2147483647, 1), 2147483647);
});

test('case 2', () => {
  assert.strictEqual(saturatingAdd(3, -4), -1);
});
