import test from 'node:test';
import assert from 'node:assert/strict';
import { repeatStr } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(repeatStr("na", 2), "nana");
});

test('case 1', () => {
  assert.strictEqual(repeatStr("!", 0), "");
});

test('case 2', () => {
  assert.strictEqual(repeatStr("go", 3), "gogogo");
});
