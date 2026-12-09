import assert from 'node:assert/strict';
import {stagePrintModules} from '../../../../../test/js-static.mjs';
import {pathToFileURL} from 'node:url';
const root = stagePrintModules('abies-road-profile-');
const {profileChartData, gradientBand, profileSegment, profileDistanceScale} = await import(pathToFileURL(`${root}/bosco/js/bosco-road-detail.js`));

for (const [length, maximum, step] of [[7892, 8000, 1000], [8000, 8000, 1000],
                                    [8000.01, 9000, 1000], [600, 600, 100], [650, 700, 100]]) {
  const axis = profileDistanceScale(length);
  assert.equal(axis.min, 0);
  assert.equal(axis.max, maximum);
  assert.equal(axis.ticks.stepSize, step);
  assert.equal(axis.ticks.autoSkip, false, 'Every distance interval must retain its label');
}

assert.equal(gradientBand(0), 0);
assert.equal(gradientBand(2.99), 0);
assert.equal(gradientBand(3), 1);
assert.equal(gradientBand(-6), 2, 'Steepness colors do not depend on direction');
assert.equal(gradientBand(100), 5);
assert.equal(gradientBand(null), null);
const profile = {points: [[0, -2], [125, 10], [250, 23], [300, null], [500, 48]], segments: [
  {start_m: 0, end_m: 250, gradient_pct: 10},
  {start_m: 250, end_m: 500, gradient_pct: null},
]};
assert.equal(profileSegment(profile, 249).gradient_pct, 10);
assert.equal(profileSegment(profile, 250).gradient_pct, null);
assert.equal(profileSegment(profile, 500).gradient_pct, null);
const data = profileChartData(profile, ['green', 'yellow', 'orange', 'red', 'darkred', 'purple'], 'gray');
assert.deepEqual(data.datasets[0].data, profile.points.map(([x, y]) => ({x, y})));
assert.equal(data.datasets[0].spanGaps, false);
assert.equal(data.datasets[0].segment.borderColor({p0: {parsed: {x: 0}}, p1: {parsed: {x: 125}}}), 'red');
assert.equal(data.datasets[0].segment.borderColor({p0: {parsed: {x: 300}}, p1: {parsed: {x: 500}}}), 'gray');
console.log('Road profiles: signed gradients, 3% bands and missing coverage passed');
