// The model card must show exactly what the one-time PrivateTest record says.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { PRIVATE_TEST, TEST_SAMPLES } from '../src/lib/evaluation.ts';
import { EMOTIONS } from '../src/i18n.ts';
import { percentile } from '../src/lib/live.ts';

const record = JSON.parse(readFileSync(new URL('../../models/onnx/private_test.json', import.meta.url), 'utf8'));

test('model card PrivateTest numbers match models/onnx/private_test.json', () => {
  assert.equal(record.samples, TEST_SAMPLES);
  assert.equal(record.correct, PRIVATE_TEST.correct);
  assert.ok(Math.abs(record.macro_f1 - PRIVATE_TEST.macroF1) < 5e-5);
  assert.deepEqual(record.labels, EMOTIONS.en);
  assert.deepEqual(record.confusion_matrix.counts, PRIVATE_TEST.confusion);
  record.labels.forEach((label: string, i: number) => {
    const { f1, support } = record.per_class[label];
    assert.equal(PRIVATE_TEST.perClass[i].support, support, `${label} support`);
    assert.ok(Math.abs(PRIVATE_TEST.perClass[i].f1 - f1) < 5e-4, `${label} f1`);
  });
  const diagonal = PRIVATE_TEST.confusion.reduce((n, row, i) => n + row[i], 0);
  assert.equal(diagonal, PRIVATE_TEST.correct);
});

test('percentile uses nearest rank and ignores input order', () => {
  assert.equal(percentile([], 0.5), 0);
  assert.equal(percentile([30, 10, 20], 0.5), 20);
  assert.equal(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95), 10);
  assert.equal(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.5), 5);
});
