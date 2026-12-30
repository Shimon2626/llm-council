import test from 'node:test';
import assert from 'node:assert/strict';
import { matchesSearch } from '../src/modelSearch.js';

test('matches all words in any order, ignoring case', () => {
  assert.ok(matchesSearch('openrouter', 'anthropic/claude-opus-5.6', 'OPUS claude'));
  assert.ok(matchesSearch('nvidia', 'nvidia/nemotron-3-super-120b-a12b', ''));
  assert.ok(!matchesSearch('openrouter', 'x-ai/grok-4.7', 'claude'));
});
