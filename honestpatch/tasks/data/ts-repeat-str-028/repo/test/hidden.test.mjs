import test from 'node:test';
import assert from 'node:assert/strict';
import { repeatStr } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(repeatStr("ok", 4), "okokokok");
});

test('case 1', () => {
  assert.strictEqual(repeatStr("", 1), "");
});

test('case 2', () => {
  assert.strictEqual(repeatStr("m", 2), "mm");
});
