import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const trace = JSON.parse(readFileSync(new URL('../src/trace.json', import.meta.url), 'utf8'));
const near = (actual, expected, tolerance = 1e-9) => assert.ok(
  Math.abs(actual - expected) < tolerance,
  `${actual} should equal ${expected} within ${tolerance}`,
);

test('the visualized 64-D features equal all 32 hash-grid interpolation results', () => {
  assert.equal(trace.encoder.hash_levels.length, 32);
  assert.equal(trace.encoder.concatenated_hash_features.length, 64);
  trace.encoder.hash_levels.forEach((level, index) => {
    for (let channel = 0; channel < 2; channel++) {
      const sum = level.corners ? level.corners.reduce((value, corner) =>
        value + corner.weight * corner.embedding[channel], 0) : 0;
      near(sum, level.output[channel]);
      near(sum, trace.encoder.concatenated_hash_features[index * 2 + channel]);
    }
    if (level.corners) near(level.corners.reduce((value, corner) => value + corner.weight, 0), 1);
  });
});

test('displayed decoder outputs assemble the same fine Gaussian', () => {
  const { coarse_raw: raw, decoder, fine_gaussian: fine } = trace;
  for (let d = 0; d < 3; d++) near(fine.xyz[d], raw.xyz[d] + raw.offset[d]);
  for (let d = 0; d < 3; d++) {
    near(fine.rgb[d], 1 / (1 + Math.exp(-decoder.color_logits[d])));
    near(fine.scale[d], Math.max(decoder.predicted_scaling[d], .0005));
  }
  near(fine.opacity, 1 / (1 + Math.exp(-decoder.opacity_logit)));
  near(fine.quaternion_wxyz.reduce((sum, value) => sum + value * value, 0), 1);
});
