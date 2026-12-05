import test from 'node:test';
import assert from 'node:assert/strict';
import { repeatStr } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(repeatStr("ab", 2), "abab");
});

test('case 1', () => {
  assert.strictEqual(repeatStr("x", 0), "");
});

test('case 2', () => {
  assert.strictEqual(repeatStr("hi", 1), "hi");
});
