// Self-tests of lib/select.mjs on the repository's real categories and methods.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { readFileSync } from 'node:fs';
import { ROOT, methodDirs, readYaml, parseFrontMatter } from '../scripts/lib.mjs';
import { loadCategories } from '../scripts/check.mjs';
import { selectMethods } from '../lib/select.mjs';
import { keyFacts, compareColumns } from '../lib/attributes.mjs';

const { categories } = loadCategories();
const methods = methodDirs().map(({ id, dir }) => ({ ...readYaml(join(dir, 'meta.yaml')), name: /^#\s+(.+)$/m.exec(parseFrontMatter(readFileSync(join(dir, 'SKILL.md'), 'utf8')).body)[1] }));
const ti = categories['time-integration'];
const ids = (r) => r.candidates.map((c) => c.id);

test('a conservative long run puts a symplectic method first', () => {
  const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian', long_time: 'yes' });
  assert.ok(['stormer-verlet', 'yoshida4', 'symplectic-euler'].includes(ids(r)[0]), ids(r).join());
  assert.ok(r.excluded.some((e) => e.id === 'backward-euler'));
});

test('constrained guidance is replaced only by an eligible and visible method', () => {
  const catalog = methods.filter((m) => m.id !== 'rattle');
  const rattle = {
    id: 'rattle',
    categories: [ti.id],
    applicability: { [ti.id]: { requires: { structure: ['separable-hamiltonian'] } } },
  };
  const form = { constraints: 'yes', structure: 'separable-hamiltonian' };
  const covered = selectMethods(ti, [...catalog, rattle], form);
  assert.equal(covered.candidates[0].id, 'rattle');
  assert.ok(!covered.outside_library.some((n) => /constraint/i.test(n.problem)));
  for (const r of [selectMethods(ti, catalog, form),
    selectMethods(ti, [...catalog, rattle], { ...form, structure: 'general' })]) {
    assert.equal(r.none_fit, true);
    assert.ok(r.outside_library.some((n) => /constraint/i.test(n.problem) && /RATTLE/.test(n.instead)));
  }
});

test('unknown required features are kept and reported as assumptions', () => {
  const r = selectMethods(ti, methods, {});
  const sv = r.candidates.find((c) => c.id === 'stormer-verlet');
  assert.ok(sv && sv.assumptions.some((a) => a.feature === 'structure'));
});

test('an empty form reports the decisive unknowns, structure and stiffness among them', () => {
  const r = selectMethods(ti, methods, {});
  const features = r.decisive_unknowns.map((d) => d.feature);
  assert.ok(features.includes('structure') && features.includes('stiff'), features.join());
  assert.ok(r.decisive_unknowns.every((d) => d.question && d.outcomes.length));
});

test('known features are not asked again', () => {
  const r = selectMethods(ti, methods, { structure: 'general', stiff: 'decaying' });
  assert.ok(!r.decisive_unknowns.some((d) => d.feature === 'structure' || d.feature === 'stiff'));
  assert.equal(ids(r)[0], 'backward-euler');
});

test('invalid input is rejected, not ignored', () => {
  assert.throws(() => selectMethods(ti, methods, { colour: 'red' }), /unknown feature "colour"/);
  assert.throws(() => selectMethods(ti, methods, { stiff: 'very' }), /no value "very"/);
  const odd = [{ ...methods.find((m) => m.id === 'rk4'), applicability: { 'time-integration': { prefers: { stiff: ['no'] } } } }];
  assert.throws(() => selectMethods(ti, odd, {}), /unknown rule "prefers"/);
});

test('key facts and comparison columns come from the category file', () => {
  const sv = methods.find((m) => m.id === 'stormer-verlet');
  assert.deepEqual(keyFacts(ti, sv.attributes['time-integration']), ['Order 2', 'Symplectic', 'Reversible', 'Explicit', '1 evaluation / step']);
  const be = methods.find((m) => m.id === 'backward-euler');
  assert.deepEqual(keyFacts(ti, be.attributes['time-integration']), ['Order 1', 'Implicit', 'L-stable', 'nonlinear solve per step']);
  assert.deepEqual(compareColumns(ti).map(([label]) => label), ['Order', 'Symplectic', 'Reversible', 'Implicit', 'Stability', 'Adaptive', 'Evals / step']);
});

const ee = categories['error-estimation'];

test('no candidates: no decisive unknowns are reported (questions that change nothing)', () => {
  const r = selectMethods(ee, methods, { runs: 'one' });
  assert.equal(r.none_fit, true);
  assert.deepEqual(r.decisive_unknowns, []);
  assert.ok(r.outside_library.some((n) => /single run/i.test(n.problem)));
});

test('irregular grid convergence gets relevant guidance outside the library', () => {
  const r = selectMethods(ee, methods, { runs: 'several', asymptotic: 'no', goal: 'error-estimate' });
  assert.equal(r.none_fit, true);
  assert.ok(r.outside_library.some(({ problem }) => /stable power of the grid spacing/.test(problem)));
});

test('when nothing favours any candidate, the guide\'s default order decides and confidence says so', () => {
  const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian' });
  assert.equal(r.candidates[0].id, 'stormer-verlet');
  assert.equal(r.confidence, 'no-signal');
  assert.notEqual(selectMethods(ti, methods, {}).candidates[0].id, 'explicit-euler');
});

test('confidence is clear when one candidate wins on conditions', () => {
  assert.equal(selectMethods(ti, methods, { structure: 'general', stiff: 'decaying', accuracy: 'low' }).confidence, 'clear');
});

test('stochastic dynamics are outside the library: no candidates, alternative given', () => {
  const r = selectMethods(ti, methods, { structure: 'stochastic-or-thermostatted' });
  assert.equal(r.none_fit, true);
  assert.ok(r.outside_library.some((n) => /Langevin/.test(n.problem) && /BAOAB/.test(n.instead)));
});

test('the published-only catalog retains its stiff accuracy fallback', () => {
  const published = methods.filter((m) => m.status === 'published');
  const r = selectMethods(ti, published, { structure: 'general', stiff: 'decaying', accuracy: 'high' });
  assert.ok(r.outside_library.some((n) => /BDF/.test(n.instead)));
  assert.equal(r.candidates[0].id, 'backward-euler');
});

test('high-accuracy stiff guidance agrees with the leading recommendation', () => {
  const form = { structure: 'general', stiff: 'decaying', accuracy: 'high' };
  const tight = selectMethods(ti, methods, form);
  assert.equal(tight.candidates[0].id, 'radau-iia-5');
  assert.deepEqual(tight.outside_library, []);

  const fixed = selectMethods(ti, methods, { ...form, step_control: 'fixed', output: 'fixed-grid' });
  assert.equal(fixed.candidates[0].id, 'bdf2');
  assert.deepEqual(fixed.outside_library, []);

  const radau = methods.find((m) => m.id === 'radau-iia-5');
  const lowerRank = {
    ...radau,
    applicability: { [ti.id]: { ...radau.applicability[ti.id], good_for: { step_control: ['tolerance'] } } },
  };
  const fallback = selectMethods(ti, [...methods.filter(({ id }) => id !== radau.id), lowerRank], form);
  assert.equal(fallback.candidates[0].id, 'backward-euler');
  assert.ok(fallback.candidates.some(({ id }) => id === radau.id) || fallback.others.some(({ id }) => id === radau.id));
  assert.ok(fallback.outside_library.some((n) => /BDF/.test(n.instead)));
});

test('incompatible answers are rejected, and never offered as decisive outcomes', () => {
  assert.throws(() => selectMethods(ti, methods, { structure: 'separable-hamiltonian', stiff: 'decaying' }), /inconsistent answers/);
  const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian' });
  const stiff = r.decisive_unknowns.find((d) => d.feature === 'stiff');
  assert.ok(!stiff || !stiff.outcomes.some((o) => o.value === 'decaying'));
});

test('excludes_when: RK4 is excluded only when a conservative system is also run for a long time', () => {
  const long = selectMethods(ti, methods, { structure: 'separable-hamiltonian', long_time: 'yes', accuracy: 'moderate', step_control: 'fixed', force_source: 'given' });
  const rk4 = long.excluded.find((e) => e.id === 'rk4');
  assert.ok(rk4 && rk4.because.some((b) => b.rule === 'excludes_when' && b.features.structure === 'separable-hamiltonian' && b.features.long_time === 'yes'));
  assert.equal(long.candidates[0].id, 'stormer-verlet');
  assert.equal(long.confidence, 'clear');
  const short = selectMethods(ti, methods, { structure: 'separable-hamiltonian', long_time: 'no' });
  assert.ok(![...short.excluded].some((e) => e.id === 'rk4'), 'short conservative runs keep RK4');
  const general = selectMethods(ti, methods, { structure: 'general', long_time: 'yes' });
  assert.ok(!general.excluded.some((e) => e.id === 'rk4'), 'long general runs keep RK4');
});

test('ties are reported as a tier, and zero-score candidates are kept apart', () => {
  const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian', long_time: 'yes' });
  assert.equal(r.confidence, 'tie');
  assert.ok(r.top_tier.length > 1 && r.top_tier.every((id) => r.candidates.find((c) => c.id === id).tier === 1));
  assert.ok(r.candidates.every((c) => c.score > 0) && r.others.every((c) => c.score === 0));
});

test('not_covered is returned in full only when nothing fits and nothing matched', () => {
  assert.deepEqual(selectMethods(ti, methods, { structure: 'general', stiff: 'decaying' }).not_covered, []);
  const r = selectMethods(ti, methods, { structure: 'stochastic-or-thermostatted' });
  assert.ok(r.excluded.every((e) => e.because[0].rule === 'not_covered' && e.because[0].features.structure === 'stochastic-or-thermostatted' && e.because[0].problem));
});

test('arbitrary output times rule out methods without dense output', () => {
  const r = selectMethods(ti, methods, { output: 'arbitrary-times' });
  for (const id of ['implicit-midpoint', 'rk4', 'stormer-verlet']) assert.ok(r.excluded.some((e) => e.id === id), id);
  assert.equal(r.candidates[0].id, 'dormand-prince-rk45');
});

test('a malformed excludes_when is rejected', () => {
  const bad = [{ ...methods.find((m) => m.id === 'rk4'), applicability: { 'time-integration': { excludes_when: [{ long_time: ['forever'] }] } } }];
  assert.throws(() => selectMethods(ti, bad, {}), /unknown value "forever"/);
});

test('fixed-step symplectic methods are excluded when adaptive steps are wanted', () => {
  const r = selectMethods(ti, methods, { step_control: 'tolerance' });
  for (const id of ['implicit-midpoint', 'symplectic-euler', 'stormer-verlet', 'yoshida4']) assert.ok(r.excluded.some((e) => e.id === id), id);
});

test('not stiff: implicit methods no longer tie with explicit ones', () => {
  const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian', long_time: 'yes', stiff: 'no' });
  assert.ok(!r.top_tier.includes('implicit-midpoint'), r.top_tier.join());
});

test('long conservative run with arbitrary output times or adaptive steps: outside the library', () => {
  for (const extra of [{ output: 'arbitrary-times' }, { step_control: 'tolerance' }]) {
    const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian', long_time: 'yes', ...extra });
    assert.equal(r.none_fit, true, JSON.stringify(extra));
    assert.ok(r.outside_library.some((n) => /symplectic method at a fixed step/i.test(n.instead)));
  }
});

test('when nothing fits, relaxations say which changed answer would give candidates', () => {
  const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian', long_time: 'yes', step_control: 'tolerance' });
  assert.equal(r.none_fit, true);
  const fixed = r.relaxations.find((x) => x.feature === 'step_control' && x.to === 'fixed');
  assert.ok(fixed && fixed.top === 'stormer-verlet', JSON.stringify(r.relaxations));
  assert.equal(r.relaxations[0].feature === 'step_control' || r.relaxations[0].feature === 'long_time' || r.relaxations[0].feature === 'structure', true);
  assert.deepEqual(selectMethods(ti, methods, { structure: 'general' }).relaxations, []);
});

test('close approaches point to regularization without excluding methods', () => {
  const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian', close_approaches: 'yes' });
  assert.ok(r.outside_library.some((n) => /Wisdom-Holman/.test(n.instead)));
  assert.ok(r.candidates.length > 0);
});

test('spec fields render order and cost as labelled fields', async () => {
  const { specFields, restFacts } = await import('../lib/attributes.mjs');
  const sv = methods.find((m) => m.id === 'stormer-verlet').attributes['time-integration'];
  assert.deepEqual(specFields(ti, sv).map((f) => [f.label, f.text, f.sup, f.after]), [['error', 'O(h', '2', ')'], ['cost', '1 f / step', null, '']]);
  const rk45 = methods.find((m) => m.id === 'dormand-prince-rk45').attributes['time-integration'];
  assert.equal(specFields(ti, rk45)[0].sup, '5');
  const be = methods.find((m) => m.id === 'backward-euler').attributes['time-integration'];
  assert.deepEqual(specFields(ti, be).map((f) => [f.text, f.sup]), [['O(h', null], ['nonlinear solve / step', null]]);
  assert.deepEqual(restFacts(ti, sv), ['Symplectic', 'Reversible', 'Explicit']);
});

test('force_source: a trainable potential puts processed-leapfrog MEAL first; a given force law excludes it', () => {
  const form = { structure: 'separable-hamiltonian', rhs_cost: 'expensive', step_control: 'fixed', output: 'fixed-grid', stiff: 'no', long_time: 'yes', accuracy: 'moderate' };
  const trained = selectMethods(ti, methods, { ...form, force_source: 'trainable' });
  assert.equal(trained.candidates[0].id, 'processed-dkd-meal');
  assert.equal(trained.confidence, 'clear');
  const given = selectMethods(ti, methods, { ...form, force_source: 'given' });
  assert.equal(given.candidates[0].id, 'stormer-verlet');
  assert.ok(given.excluded.some((e) => e.id === 'processed-dkd-meal' && e.because.some((b) => b.feature === 'force_source')));
  const unknown = selectMethods(ti, methods, form);
  assert.equal(unknown.candidates[0].id, 'stormer-verlet');
  assert.ok(unknown.decisive_unknowns.some((d) => d.feature === 'force_source'));
});

test('SSP requirements constrain eligibility even with competing cost or reuse signals', () => {
  const form = {
    structure: 'general', stiff: 'no', accuracy: 'moderate', step_control: 'fixed',
    output: 'fixed-grid', constraints: 'no', rhs_cost: 'expensive',
    ...(ti.features.some(({ id }) => id === 'ode_family_reuse') ? { ode_family_reuse: 'yes' } : {}),
  };
  const unknown = selectMethods(ti, methods, form);
  assert.ok(unknown.decisive_unknowns.some((f) => f.feature === 'ssp_property'
    && f.outcomes.some(({ value, top }) => value === 'required' && top === 'ssprk33')));

  const required = selectMethods(ti, methods, { ...form, ssp_property: 'required' });
  assert.deepEqual(ids(required), ['ssprk33']);
  assert.deepEqual(required.others, []);
  assert.deepEqual(required.outside_library, []);
  assert.ok(required.excluded.find((m) => m.id === 'rk4').because
    .some((reason) => reason.features?.ssp_property === 'required'));

  const unchecked = selectMethods(ti, methods, { ...form, ssp_property: 'unchecked' });
  assert.equal(unchecked.none_fit, true);
  assert.ok(unchecked.outside_library.some((n) => /forward Euler bound/.test(n.instead)));
  assert.equal(unchecked.relaxations[0].top, 'ssprk33');
  assert.equal(unchecked.relaxations[0].to, 'required');

  const adaptive = selectMethods(ti, methods, { ...form, step_control: 'tolerance', ssp_property: 'required' });
  assert.equal(adaptive.none_fit, true);
  assert.ok(adaptive.outside_library.some((n) => /forward Euler bound/.test(n.instead)));
  assert.equal(adaptive.relaxations[0].top, 'ssprk33');
  assert.equal(adaptive.relaxations[0].feature, 'step_control');

  const unneeded = selectMethods(ti, methods, { ...form, ssp_property: 'unneeded' });
  assert.ok(unneeded.excluded.some((m) => m.id === 'ssprk33'));
  assert.equal(unneeded.none_fit, false);

  const published = methods.filter((m) => m.status === 'published');
  const publishedForm = { ...form, ssp_property: 'required' };
  const withoutDraft = selectMethods(ti, published, publishedForm);
  assert.equal(withoutDraft.none_fit, false);
  assert.deepEqual(withoutDraft.outside_library, []);
});
