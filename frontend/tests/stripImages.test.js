import test from 'node:test';
import assert from 'node:assert/strict';
import { stripImageData } from '../src/stripImages.js';

test('removes embedded image data and keeps the text around it', () => {
  const md = 'before ![][image1]\n[image1]: <data:image/png;base64,iVBORw0KGgo=>\nafter';
  assert.equal(stripImageData(md), 'before ![][image1]\n[image1]: <[embedded image removed]>\nafter');
});
