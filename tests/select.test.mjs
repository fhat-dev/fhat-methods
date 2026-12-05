// Self-tests of lib/select.mjs on the repository's real categories and methods.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { readFileSync } from 'node:fs';
import { ROOT, methodDirs, readYaml, parseFrontMatter } from '../scripts/lib.mjs';
import { loadCategories } from '../scripts/check.mjs';
import { selectMethods } from '../lib/select.mjs';
import { keyFacts, compareColumns, specFields, attributeErrors } from '../lib/attributes.mjs';

const { categories } = loadCategories();
const methods = methodDirs().map(({ id, dir }) => ({ ...readYaml(join(dir, 'meta.yaml')), name: /^#\s+(.+)$/m.exec(parseFrontMatter(readFileSync(join(dir, 'SKILL.md'), 'utf8')).body)[1] }));
const ti = categories['time-integration'];
const ids = (r) => r.candidates.map((c) => c.id);

test('stationary diffusion inference explains why a deterministic trajectory is outside scope', () => {
  const category = categories['learning-effective-dynamics'];
  const form = { observations: 'pairs', state: 'vector', goal: 'stationary-physics' };
  const out = selectMethods(category, methods, { ...form, fluctuations: 'deterministic' });
  assert.equal(out.none_fit, true);
  assert.ok(out.outside_library.some((entry) => /require a stochastic evolution law/i.test(entry.problem)));

  const covered = selectMethods(category, methods, {
    ...form, fluctuations: 'diffusion', invariant_density: 'supported',
  });
  assert.deepEqual(ids(covered), ['uidd']);
  assert.deepEqual(covered.outside_library, []);
});

test('finite-lag loss accuracy changes the preferred stochastic predictor', () => {
  const category = categories['learning-effective-dynamics'];
  const form = { observations: 'pairs', state: 'vector', fluctuations: 'diffusion', goal: 'prediction' };
  const adequate = selectMethods(category, methods, { ...form, euler_fit: 'adequate' });
  assert.deepEqual(ids(adequate), ['stochastic-onsagernet']);
  const dynGmaExclusion = adequate.excluded.find(({ id }) => id === 'dyngma');
  assert.ok(dynGmaExclusion?.because.some((reason) => reason.rule === 'excludes'
    && reason.feature === 'euler_fit' && reason.value === 'adequate'));

  const inadequate = selectMethods(category, methods, { ...form, euler_fit: 'inadequate' });
  assert.deepEqual(ids(inadequate), ['dyngma']);
  const onsagerExclusion = inadequate.excluded.find(({ id }) => id === 'stochastic-onsagernet');
  assert.ok(onsagerExclusion?.because.some((reason) => reason.rule === 'excludes_when'
    && reason.features.goal === 'prediction' && reason.features.euler_fit === 'inadequate'));

  for (const features of [form, { ...form, euler_fit: 'unknown' }]) {
    const unknown = selectMethods(category, methods, features);
    assert.deepEqual(ids(unknown).sort(), ['dyngma', 'stochastic-onsagernet']);
    assert.ok(unknown.decisive_unknowns.some(({ feature }) => feature === 'euler_fit'));
  }
  const closure = selectMethods(category, methods, { ...form, goal: 'closure', euler_fit: 'inadequate' });
  assert.deepEqual(ids(closure), ['stochastic-onsagernet']);
});

test('arbitrarily indexed particle frames select the permutation-invariant closure', () => {
  const category = categories['learning-effective-dynamics'];
  const form = { observations: 'pairs', state: 'vector', fluctuations: 'diffusion', goal: 'closure' };
  const pick = (particle_order) => selectMethods(category, methods, { ...form, particle_order });

  assert.deepEqual(ids(pick('invariant')), ['permutation-invariant-macrodynamics']);
  assert.deepEqual(ids(pick('no-requirement')), ['stochastic-onsagernet']);
  const unknown = pick('unknown');
  assert.deepEqual(ids(unknown), ['stochastic-onsagernet']);
  assert.ok(unknown.decisive_unknowns.some(({ feature }) => feature === 'particle_order'));

  const prediction = selectMethods(category, methods, {
    ...form, goal: 'prediction', particle_order: 'invariant', euler_fit: 'inadequate',
  });
  assert.deepEqual(ids(prediction), ['dyngma']);
});

test('deterministic closure selects the invariant particle route when required', () => {
  const category = categories['learning-effective-dynamics'];
  const form = { observations: 'pairs', state: 'vector', fluctuations: 'deterministic', goal: 'closure' };
  const covered = selectMethods(category, methods, { ...form, particle_order: 'invariant' });
  assert.deepEqual(ids(covered), ['permutation-invariant-macrodynamics']);
  assert.deepEqual(covered.outside_library, []);

  const unknown = selectMethods(category, methods, form);
  assert.ok(unknown.decisive_unknowns.some(({ feature }) => feature === 'particle_order'));
  const ordered = selectMethods(category, methods, { ...form, particle_order: 'no-requirement' });
  assert.equal(ordered.none_fit, true);
  assert.ok(ordered.outside_library.some(({ problem }) => /deterministic closure/.test(problem)));
});

test('deterministic closure with an unknown state excludes Spectral OnsagerNet', () => {
  const category = categories['learning-effective-dynamics'];
  const form = { observations: 'pairs', state: 'unknown', fluctuations: 'deterministic', goal: 'closure' };
  for (const particle_order of ['invariant', 'unknown']) {
    const result = selectMethods(category, methods, { ...form, particle_order });
    assert.deepEqual(ids(result), ['permutation-invariant-macrodynamics']);
    assert.ok(result.excluded.some(({ id, because }) => id === 'spectral-onsagernet'
      && because.some(({ rule, feature }) => rule === 'excludes' && feature === 'goal')));
    assert.ok(result.candidates[0].assumptions.some(({ feature }) => feature === 'state'));
  }

  const outside = selectMethods(category, methods, { ...form, particle_order: 'no-requirement' });
  assert.equal(outside.none_fit, true);
  assert.ok(outside.outside_library.some(({ problem }) => /deterministic closure/.test(problem)));
});

test('a conservative long run puts a symplectic method first', () => {
  const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian', long_time: 'yes' });
  assert.ok(['stormer-verlet', 'yoshida4', 'symplectic-euler'].includes(ids(r)[0]), ids(r).join());
  assert.ok(r.excluded.some((e) => e.id === 'backward-euler'));
});

test('Euler and explicit midpoint exclude long runs of either Hamiltonian structure', () => {
  const stubs = ['explicit-euler', 'explicit-midpoint'];
  const base = { stiff: 'no', step_control: 'fixed', output: 'fixed-grid', constraints: 'no' };
  for (const structure of ['separable-hamiltonian', 'nonseparable-hamiltonian']) {
    const result = selectMethods(ti, methods, { ...base, structure, long_time: 'yes' });
    for (const id of stubs) {
      const entry = result.excluded.find((m) => m.id === id);
      assert.ok(entry?.because.some((r) => r.rule === 'excludes_when'
        && r.features.structure === structure && r.features.long_time === 'yes'), id);
    }
  }
  for (const changes of [{ structure: 'general', long_time: 'yes' },
    { structure: 'separable-hamiltonian', long_time: 'no' }, { structure: 'nonseparable-hamiltonian' }]) {
    const result = selectMethods(ti, methods, { ...base, ...changes });
    for (const id of stubs) assert.ok([...result.candidates, ...result.others].some((m) => m.id === id), id);
  }
});

test('RATTLE covers compatible holonomic constraints on the fixed grid', () => {
  const form = { constraints: 'yes', structure: 'separable-hamiltonian', step_control: 'fixed', stiff: 'no' };
  const covered = selectMethods(ti, methods, form);
  assert.deepEqual(ids(covered), ['rattle']);
  assert.deepEqual(covered.outside_library, []);
  for (const changes of [{ structure: 'general' }, { step_control: 'tolerance' }, { output: 'arbitrary-times' }]) {
    const outside = selectMethods(ti, methods, { ...form, ...changes });
    assert.equal(outside.none_fit, true);
    assert.ok(outside.outside_library.some((n) => /Holonomic/i.test(n.problem)));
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

test('learned RK leads for compatible repeated ODE solves on a fixed grid', () => {
  const fixedFamily = {
    structure: 'general', stiff: 'no', step_control: 'fixed', output: 'fixed-grid',
    constraints: 'no', long_time: 'no', ode_family_reuse: 'yes',
  };
  for (const extras of [{ rhs_cost: 'expensive', accuracy: 'moderate' }, { rhs_cost: 'cheap' }]) {
    const result = selectMethods(ti, methods, { ...fixedFamily, ...extras });
    assert.equal(result.candidates[0].id, 'learned-rk');
    assert.equal(result.candidates[0].tier, 1);
  }
  const oneOff = selectMethods(ti, methods, { ...fixedFamily, ode_family_reuse: 'no' });
  assert.ok(oneOff.excluded.some(({ id }) => id === 'learned-rk'));
  const learned = methods.find(({ id }) => id === 'learned-rk');
  assert.deepEqual(specFields(ti, learned.attributes['time-integration']).map(({ label, text }) => [label, text]),
    [['error', 'depends on use'], ['cost', 'depends on use']]);
});

test('"varies" needs a category that allows it and a note, and shows as such', () => {
  const learned = methods.find(({ id }) => id === 'learned-rk').attributes['time-integration'];
  assert.deepEqual(attributeErrors(ti, learned), []);
  assert.ok(keyFacts(ti, learned).includes('Order depends on use'));
  assert.ok(keyFacts(ti, learned).includes('Evaluations / step depend on use'));
  const cells = Object.fromEntries(compareColumns(ti).map(([label, cell]) => [label, cell(learned)]));
  assert.equal(cells.Order, 'depends on use');
  assert.equal(cells['Evals / step'], 'depends on use');
  const { order_note, ...withoutNote } = learned;
  assert.ok(attributeErrors(ti, withoutNote).some((e) => /"order" is "varies", so order_note/.test(e)));
  assert.ok(attributeErrors(ti, { ...learned, stability: 'varies' }).some((e) => /"stability" cannot be "varies"/.test(e)));
  // Leaving the order out is still an error: "varies" has to be said explicitly.
  const { order, ...withoutOrder } = learned;
  assert.ok(attributeErrors(ti, withoutOrder).includes('missing attribute "order"'));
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

test('high-accuracy stiff integration selects Radau or fixed-grid BDF2', () => {
  const form = { structure: 'general', stiff: 'decaying', accuracy: 'high' };
  const tight = selectMethods(ti, methods, form);
  assert.equal(tight.candidates[0].id, 'radau-iia-5');
  assert.deepEqual(tight.outside_library, []);

  const fixed = selectMethods(ti, methods, { ...form, step_control: 'fixed', output: 'fixed-grid' });
  assert.equal(fixed.candidates[0].id, 'bdf2');
  assert.deepEqual(fixed.outside_library, []);
});

test('incompatible answers are rejected, and never offered as decisive outcomes', () => {
  assert.throws(() => selectMethods(ti, methods, { structure: 'separable-hamiltonian', stiff: 'decaying' }), /inconsistent answers/);
  const r = selectMethods(ti, methods, { structure: 'separable-hamiltonian' });
  const stiff = r.decisive_unknowns.find((d) => d.feature === 'stiff');
  assert.ok(!stiff || !stiff.outcomes.some((o) => o.value === 'decaying'));
});

test('RK4 remains eligible for ordinary short or nonconservative scenarios', () => {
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

test('short high-accuracy canonical fixed steps prefer Gauss–Legendre', () => {
  const form = {
    structure: 'nonseparable-hamiltonian', stiff: 'no', accuracy: 'high', long_time: 'no',
    step_control: 'fixed', output: 'fixed-grid', constraints: 'no', purpose: 'production',
  };
  const canonical = selectMethods(ti, methods, form);
  assert.equal(canonical.candidates[0].id, 'gauss-legendre-4');
  assert.equal(canonical.confidence, 'clear');
  assert.ok(canonical.excluded.some((e) => e.id === 'rk4'
    && e.because.some((b) => b.rule === 'excludes_when' && b.features.accuracy === 'high')));
  assert.equal(selectMethods(ti, methods, { ...form, structure: 'general' }).candidates[0].id, 'rk4');
  assert.ok(!selectMethods(ti, methods, { ...form, accuracy: 'moderate' }).excluded.some((e) => e.id === 'rk4'));
});

test('a damped-mechanics alternative requires a geometric preservation requirement', () => {
  const form = {
    structure: 'dissipative-or-driven', stiff: 'no', long_time: 'yes', step_control: 'fixed',
    output: 'fixed-grid', constraints: 'no', ode_family_reuse: 'no', ssp_property: 'unneeded',
  };
  const forcing = selectMethods(ti, methods, { ...form, rhs_cost: 'expensive', accuracy: 'high' });
  assert.ok(forcing.top_tier.includes('adams-bashforth-moulton-4'));
  assert.deepEqual(forcing.outside_library, []);
  const diffusion = selectMethods(ti, methods, { ...form, damped_geometry: 'no', rhs_cost: 'cheap', accuracy: 'moderate' });
  assert.ok(diffusion.top_tier.includes('implicit-trapezoidal'));
  assert.deepEqual(diffusion.outside_library, []);
  const geometry = selectMethods(ti, methods, { ...form, damped_geometry: 'yes' });
  assert.equal(geometry.none_fit, true);
  assert.ok(geometry.outside_library.some(({ instead }) => /Conformal symplectic/.test(instead)));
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
  for (const id of ['explicit-euler', 'explicit-midpoint', 'implicit-midpoint', 'rk4', 'stormer-verlet']) {
    assert.ok(r.excluded.some((e) => e.id === id), id);
  }
  assert.equal(r.candidates[0].id, 'dormand-prince-rk45');
});

test('a malformed excludes_when is rejected', () => {
  const bad = [{ ...methods.find((m) => m.id === 'rk4'), applicability: { 'time-integration': { excludes_when: [{ long_time: ['forever'] }] } } }];
  assert.throws(() => selectMethods(ti, bad, {}), /unknown value "forever"/);
});

test('fixed-step methods are excluded when adaptive steps are wanted', () => {
  const r = selectMethods(ti, methods, { step_control: 'tolerance' });
  for (const id of ['explicit-euler', 'explicit-midpoint', 'implicit-midpoint', 'symplectic-euler', 'stormer-verlet', 'yoshida4']) {
    assert.ok(r.excluded.some((e) => e.id === id), id);
  }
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

test('ode_family_reuse: a reusable family puts learned RK first; a one-off solve excludes it; unknown asks', () => {
  const form = { structure: 'general', stiff: 'no', step_control: 'fixed', output: 'fixed-grid', constraints: 'no', long_time: 'no', rhs_cost: 'expensive', accuracy: 'moderate' };
  const reuse = selectMethods(ti, methods, { ...form, ode_family_reuse: 'yes' });
  assert.equal(reuse.candidates[0].id, 'learned-rk');
  assert.equal(reuse.confidence, 'clear');
  const oneOff = selectMethods(ti, methods, { ...form, ode_family_reuse: 'no' });
  assert.equal(oneOff.candidates[0].id, 'adams-bashforth-moulton-4');
  const cheap = selectMethods(ti, methods, { ...form, ode_family_reuse: 'no', rhs_cost: 'cheap' });
  assert.equal(cheap.candidates[0].id, 'rk4');
  assert.ok(oneOff.excluded.some((e) => e.id === 'learned-rk' && e.because.some((b) => b.feature === 'ode_family_reuse')));
  const unknown = selectMethods(ti, methods, form);
  assert.ok(unknown.decisive_unknowns.some((d) => d.feature === 'ode_family_reuse'));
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
  assert.deepEqual(ids(required), ['ssprk33', 'explicit-euler']);
  assert.deepEqual(required.others, []);
  assert.deepEqual(required.outside_library, []);
  assert.ok(required.excluded.find((m) => m.id === 'rk4').because
    .some((reason) => reason.rule === 'excludes' && reason.feature === 'ssp_property'));
  const firstOrder = selectMethods(ti, methods, { ...form, ssp_property: 'required', accuracy: 'low', purpose: 'teaching-or-prototype' });
  assert.ok(firstOrder.top_tier.includes('explicit-euler'));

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

  const offGrid = selectMethods(ti, methods, { ...form, output: 'arbitrary-times', ssp_property: 'required' });
  assert.equal(offGrid.none_fit, true);
  assert.ok(offGrid.outside_library.some((n) => /forward Euler bound/.test(n.instead)));

  const unneeded = selectMethods(ti, methods, { ...form, ssp_property: 'unneeded' });
  assert.ok(unneeded.excluded.some((m) => m.id === 'ssprk33'));
  assert.equal(unneeded.none_fit, false);
});

test('PDE solution operator rankings depend on the grid, shared sensors and available query features', () => {
  const category = categories['pde-operator-learning'];
  const fno = 'fourier-neural-operator';
  const deep = 'deeponet';
  const graph = 'graph-kernel-network';
  const outputs = ['at-input-locations', 'on-another-cartesian-grid', 'at-scattered-points'];
  for (const [input_layout, input_locations, available, unavailable] of [
    ['cartesian-grid', 'shared-locations', [fno, fno, deep], [fno, deep, deep]],
    ['cartesian-grid', 'varying-locations', [fno, fno, graph], [fno, null, null]],
    ['other-sampling', 'shared-locations', [deep, deep, deep], [deep, deep, deep]],
    ['other-sampling', 'varying-locations', [graph, graph, graph], [graph, null, null]],
  ]) {
    for (const [query_features, expected] of Object.entries({ available, unavailable })) {
      for (const [index, output_locations] of outputs.entries()) {
        const form = { input_layout, input_locations, output_locations, query_features };
        const result = selectMethods(category, methods, form);
        assert.equal(ids(result)[0] ?? null, expected[index], JSON.stringify(form));
        if (!expected[index]) assert.equal(result.outside_library.length, 1);
      }
    }
  }
});
