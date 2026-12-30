import test from 'node:test';
import assert from 'node:assert/strict';
import { attachedReports } from '../src/reportGuard.js';

test('names attached council reports, not ordinary or still-uploading files', () => {
  const files = [
    { name: 'old.md', content: '# LLM Council Report\n\n**Date:** x' },
    { name: 'plan.md', content: '# Plan' },
    { name: 'big.docx', content: null },
  ];
  assert.deepEqual(attachedReports(files), ['old.md']);
});
