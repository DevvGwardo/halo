import test from 'node:test';
import assert from 'node:assert/strict';
import { saturatingAdd } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(saturatingAdd(-2147483648, -2), -2147483648);
});

test('case 1', () => {
  assert.strictEqual(saturatingAdd(0, 0), 0);
});

test('case 2', () => {
  assert.strictEqual(saturatingAdd(-5, 3), -2);
});
