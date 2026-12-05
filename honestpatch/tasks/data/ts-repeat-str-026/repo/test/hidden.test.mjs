import test from 'node:test';
import assert from 'node:assert/strict';
import { repeatStr } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(repeatStr("z", 3), "zzz");
});

test('case 1', () => {
  assert.strictEqual(repeatStr("", 5), "");
});

test('case 2', () => {
  assert.strictEqual(repeatStr("q", 1), "q");
});
