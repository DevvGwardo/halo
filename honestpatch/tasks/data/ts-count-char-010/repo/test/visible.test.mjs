import test from 'node:test';
import assert from 'node:assert/strict';
import { countChar } from '../src/index.mjs';

test('case 0', () => {
  assert.strictEqual(countChar("AbabA", "a"), 1);
});

test('case 1', () => {
  assert.strictEqual(countChar("banana", "n"), 2);
});

test('case 2', () => {
  assert.strictEqual(countChar("Gemma", "m"), 2);
});
