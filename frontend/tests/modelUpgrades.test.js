import test from 'node:test';
import assert from 'node:assert/strict';
import { upgradeSeat, upgradeSeats } from '../src/modelUpgrades.js';

const or = (model) => ({ provider: 'openrouter', model });

test('saved seats move to current versions without duplicates, gone models drop', () => {
  const saved = [or('anthropic/claude-opus-5.5'), or('anthropic/claude-opus-5.6'), or('poolside/laguna-s-2.1:free')];
  assert.deepEqual(upgradeSeats(saved), [or('anthropic/claude-opus-5.6')]);
});

test('other choices are left alone', () => {
  assert.equal(upgradeSeat(null), null);
  const nvidia = { provider: 'nvidia', model: 'nvidia/nemotron-3-super-120b-a12b' };
  assert.equal(upgradeSeat(nvidia), nvidia);
});
