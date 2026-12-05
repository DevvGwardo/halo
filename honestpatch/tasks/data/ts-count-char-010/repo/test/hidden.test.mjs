import test from 'node:test';
import assert from 'node:assert/strict';
import { countChar } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(countChar("aAaA", "A"), 2);
});

test('case 1', () => {
  assert.strictEqual(countChar("Mississippi", "s"), 4);
});

test('case 2', () => {
  assert.strictEqual(countChar("", "x"), 0);
});
