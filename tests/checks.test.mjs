// Self-tests: the checks must accept this repository and reject the fixtures.
import { test, after } from 'node:test';
import { cpSync, mkdtempSync, readdirSync, renameSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { checkMethods } from '../scripts/check.mjs';
import { scanMethods } from '../scripts/scan.mjs';

// The fixtures store SKILL.md as SKILL.fixture.md so that skill crawlers and
// `npx skills add` never list them as installable skills; materialize a copy
// with the real file name before checking it.
function badFixtures() {
  const src = fileURLToPath(new URL('./fixtures/bad', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-bad-'));
  cpSync(src, tmp, { recursive: true });
  const rename = (dir) => {
    for (const e of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, e.name);
      if (e.isDirectory()) rename(path);
      else if (e.name === 'SKILL.fixture.md') renameSync(path, join(dir, 'SKILL.md'));
    }
  };
  rename(tmp);
  return tmp;
}
const BAD = badFixtures();
after(() => rmSync(BAD, { recursive: true, force: true }));
const has = (list, re) => list.some((e) => re.test(e));

test('the repository passes check and scan', () => {
  assert.deepEqual(checkMethods().errors, []);
  assert.deepEqual(scanMethods().errors, []);
});

test('check rejects an invalid meta.yaml and SKILL.md', () => {
  const { errors } = checkMethods(BAD, { coverage: false });
  for (const re of [
    /broken-meta: meta\.yaml \/version/,
    /broken-meta: meta\.yaml \/status/,
    /broken-meta: meta\.yaml \/title/,
    /broken-meta: meta\.yaml \/sources/,
    /broken-meta: meta\.yaml \/attributes/,
    /broken-meta: meta\.yaml id "wrong-id"/,
    /broken-meta: SKILL\.md name "Broken_Meta"/,
    /broken-meta: SKILL\.md description is empty/,
    /broken-meta: SKILL\.md is missing a section/,
    /broken-meta: references unknown method "no-such-method"/,
    /broken-meta: full skill has no reference\//,
    /broken-meta: full skill has no checks\//,
    /broken-meta: full skill has no checks\/cases\.json/,
  ]) assert.ok(has(errors, re), `expected an error matching ${re}\n${errors.join('\n')}`);
});

test('scan flags network, processes, writes, binaries and override phrases', () => {
  const { errors } = scanMethods(BAD);
  for (const re of [
    /leaky-method\/verify\/check\.py: network module/,
    /leaky-method\/verify\/check\.py: process or native-code module/,
    /leaky-method\/verify\/check\.py: open\(\) for writing/,
    /leaky-method\/blob\.bin: file type/,
    /leaky-method\/SKILL\.md: instruction-override phrase/,
    /leaky-method\/SKILL\.md: download command/,
  ]) assert.ok(has(errors, re), `expected an error matching ${re}\n${errors.join('\n')}`);
  assert.ok(!has(errors, /dynamic code execution/), 're.compile must not count as dynamic code');
  assert.equal(errors.filter((e) => /open\(\) for writing/.test(e)).length, 1);
});

test('scan allows only exactly pinned, allowlisted dependencies outside reproduce/', () => {
  const { errors } = scanMethods(BAD);
  const deps = errors.filter((e) => e.startsWith('leaky-method/verify/deps.py: '));
  for (const re of [
    /dependency "scipy==1\.16\.3" is not allowed outside reproduce\/; allowed: numpy/,
    /dependency "numpy>=2" is not pinned exactly/,
    /dependency "numpy\[dev\]==2\.3\.5": extras and markers are only allowed in reproduce\//,
    /PEP 723 key "tool\.uv\.index-url" is only allowed in reproduce\//,
  ]) assert.ok(has(deps, re), `expected an error matching ${re}\n${errors.join('\n')}`);
  assert.equal(deps.length, 4, deps.join('\n'));
});

test('scan applies the code rules to reproduce/ and allows lockfiles only there', () => {
  const { errors } = scanMethods(BAD);
  for (const re of [
    /leaky-method\/reproduce\/train\.py: network module/,
    /leaky-method\/reproduce\/train\.py: dependency "scipy>=1\.10" is not pinned exactly/,
    /leaky-method\/reference\/uv\.lock: lockfiles are only allowed as reproduce\/<name>\.py\.lock/,
    /leaky-method\/reproduce\/other\.lock: lockfiles are only allowed as reproduce\/<name>\.py\.lock/,
  ]) assert.ok(has(errors, re), `expected an error matching ${re}\n${errors.join('\n')}`);
  assert.ok(!has(errors, /torch/), 'pinned packages off the allowlist are fine in reproduce/');
  assert.ok(!has(errors, /reproduce\/train\.py\.lock/), 'a script\'s lockfile is allowed in reproduce/');
});

test('check catches an example that contradicts the method\'s applicability', async () => {
  const { mkdtempSync, cpSync, readFileSync, writeFileSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-check-'));
  try {
    cpSync(join(ROOT, 'categories'), join(tmp, 'categories'), { recursive: true });
    for (const id of ['rk4', 'backward-euler']) cpSync(join(ROOT, 'methods', id), join(tmp, 'methods', id), { recursive: true });
    const meta = join(tmp, 'methods/rk4/meta.yaml');
    // Claim RK4 fits a stiff problem, which its own excludes rule rules out.
    const text = readFileSync(meta, 'utf8');
    const at = text.indexOf('examples:');
    writeFileSync(meta, text.slice(0, at) + text.slice(at).replace('stiff: "no"', 'stiff: decaying'));
    const { errors } = checkMethods(tmp, { coverage: false });
    assert.ok(errors.some((e) => /rk4: examples\[0\] should fit, but it is excluded \(excludes stiff=decaying\)/.test(e)), errors.join('\n'));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('check rejects drafts and only_with, and old formats, pointing to the migration', async () => {
  const { mkdtempSync, cpSync, readFileSync, writeFileSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-check-'));
  try {
    cpSync(join(ROOT, 'categories'), join(tmp, 'categories'), { recursive: true });
    cpSync(join(ROOT, 'methods'), join(tmp, 'methods'), { recursive: true });
    assert.deepEqual(checkMethods(tmp, { coverage: false }).errors, []);
    // A question and a guide passage marked only_with (format 1), and a draft method.
    const catPath = join(tmp, 'categories/time-integration.yaml');
    const cat = readFileSync(catPath, 'utf8');
    const anchor = 'solver does. ';
    assert.ok(cat.includes(anchor) && cat.includes('  - id: ode_family_reuse\n'));
    const covIndex = cat.indexOf('\nnot_covered:');
    const firstWhen = cat.indexOf('    when:', covIndex);
    assert.ok(covIndex > 0 && firstWhen > covIndex);
    const withCoverage = `${cat.slice(0, firstWhen)}    unless_with: [learned-rk]\n    only_with: [learned-rk]\n${cat.slice(firstWhen)}\noptional_methods: [learned-rk]\n`;
    writeFileSync(catPath, withCoverage
      .replace('  - id: ode_family_reuse\n', '  - id: ode_family_reuse\n    only_with: [learned-rk]\n')
      .replace(anchor, `${anchor}<!-- only_with: learned-rk -->Text for learned RK only. <!-- /only_with -->`));
    const metaPath = join(tmp, 'methods/learned-rk/meta.yaml');
    writeFileSync(metaPath, readFileSync(metaPath, 'utf8').replace(/^status: published$/m, 'status: draft'));
    let { errors } = checkMethods(tmp, { coverage: false });
    for (const re of [
      /categories\/time-integration\.yaml: feature "ode_family_reuse": only_with was removed in format 2: drafts live on their own branches/,
      /categories\/time-integration\.yaml: guide: <!-- only_with --> passages were removed in format 2: drafts live on their own branches/,
      /learned-rk: status: draft was removed in schema_version 3: drafts live on their own branches/,
      /categories\/time-integration\.yaml: not_covered\[0\]: unless_with is not part of format 2: drafts live on their own branches/,
      /categories\/time-integration\.yaml: not_covered\[0\]: only_with is not part of format 2: drafts live on their own branches/,
      /categories\/time-integration\.yaml: optional_methods is not part of format 2: drafts live on their own branches/,
    ]) assert.ok(has(errors, re), `expected an error matching ${re}\n${errors.join('\n')}`);
    // Old formats are refused with the migration command.
    writeFileSync(catPath, cat.replace(/^format: 2$/m, 'format: 1'));
    writeFileSync(metaPath, readFileSync(metaPath, 'utf8').replace(/^schema_version: 3$/m, 'schema_version: 2'));
    ({ errors } = checkMethods(tmp, { coverage: false }));
    assert.ok(has(errors, /categories\/time-integration\.yaml: format is 1, expected 2; run node scripts\/migrate\/2-to-3\.mjs/), errors.join('\n'));
    assert.ok(has(errors, /learned-rk: schema_version is 2, expected 3; run node scripts\/migrate\/2-to-3\.mjs/), errors.join('\n'));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('migration 2-to-3 refuses drafts and only_with without changing any file, and migrates the rest', async () => {
  const { mkdtempSync, cpSync, readFileSync, writeFileSync, rmSync, readdirSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const { spawnSync } = await import('node:child_process');
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-migrate-'));
  const files = () => ['categories/time-integration.yaml', 'categories/error-estimation.yaml', 'methods/rk4/meta.yaml', 'methods/learned-rk/meta.yaml']
    .map((f) => readFileSync(join(tmp, f), 'utf8'));
  const run = () => spawnSync(process.execPath, [join(ROOT, 'scripts/migrate/2-to-3.mjs'), tmp], { encoding: 'utf8' });
  try {
    cpSync(join(ROOT, 'categories'), join(tmp, 'categories'), { recursive: true });
    cpSync(join(ROOT, 'methods'), join(tmp, 'methods'), { recursive: true });
    // Turn the copy back into the old formats.
    const old = (rel, from, to) => { const p = join(tmp, rel); writeFileSync(p, readFileSync(p, 'utf8').replace(from, to)); };
    const cats = readdirSync(join(tmp, 'categories')).filter((f) => f.endsWith('.yaml'));
    const ids = readdirSync(join(tmp, 'methods'));
    for (const f of cats) old(`categories/${f}`, /^format: 2$/m, 'format: 1');
    for (const m of ids) old(`methods/${m}/meta.yaml`, /^schema_version: 3$/m, 'schema_version: 2');
    const v2 = files();
    // A draft and only_with markers: refused, nothing written.
    old('methods/learned-rk/meta.yaml', /^status: published$/m, 'status: draft');
    old('categories/time-integration.yaml', '  - id: ode_family_reuse\n', '  - id: ode_family_reuse\n    only_with: [learned-rk]\n');
    old('categories/time-integration.yaml', 'solver does. ', 'solver does. <!-- only_with: learned-rk -->Text. <!-- /only_with -->');
    const before = files();
    let res = run();
    assert.equal(res.status, 1, res.stdout + res.stderr);
    assert.match(res.stdout, /error: learned-rk: status: draft\. drafts live on their own branches/);
    assert.match(res.stdout, /error: categories\/time-integration\.yaml: feature "ode_family_reuse" has only_with: \["learned-rk"\]\. drafts live on their own branches/);
    assert.match(res.stdout, /error: categories\/time-integration\.yaml: the guide has <!-- only_with --> passages/);
    assert.match(res.stdout, /no file was changed/);
    assert.deepEqual(files(), before);
    // Without them, every file is migrated, only its version line changes, and check passes.
    const restore = ['categories/time-integration.yaml', 'categories/error-estimation.yaml', 'methods/rk4/meta.yaml', 'methods/learned-rk/meta.yaml'];
    restore.forEach((f, i) => writeFileSync(join(tmp, f), v2[i]));
    res = run();
    assert.equal(res.status, 0, res.stdout + res.stderr);
    assert.match(res.stdout, new RegExp(`migrate 2-to-3: ${cats.length + ids.length} file\\(s\\) migrated`));
    restore.forEach((f) => assert.equal(readFileSync(join(tmp, f), 'utf8'), readFileSync(join(ROOT, f), 'utf8')));
    assert.deepEqual(checkMethods(tmp, { coverage: false }).errors, []);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('check requires a note attribute for a category attribute that may vary', async () => {
  const { mkdtempSync, cpSync, readFileSync, writeFileSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-check-'));
  try {
    cpSync(join(ROOT, 'categories'), join(tmp, 'categories'), { recursive: true });
    cpSync(join(ROOT, 'methods'), join(tmp, 'methods'), { recursive: true });
    const catPath = join(tmp, 'categories/time-integration.yaml');
    writeFileSync(catPath, readFileSync(catPath, 'utf8').replace('varies_note: order_note', 'varies_note: no_such_note'));
    const { errors } = checkMethods(tmp, { coverage: false });
    assert.ok(errors.some((e) => /attribute "order": varies needs varies_label and varies_note/.test(e)), errors.join('\n'));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('check requires role, short and year on sources and validates implementations', async () => {
  const { mkdtempSync, cpSync, readFileSync, writeFileSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const YAML = (await import('yaml')).default;
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-check-'));
  try {
    cpSync(join(ROOT, 'categories'), join(tmp, 'categories'), { recursive: true });
    cpSync(join(ROOT, 'methods'), join(tmp, 'methods'), { recursive: true });
    const path = join(tmp, 'methods/rk4/meta.yaml');
    const meta = YAML.parse(readFileSync(path, 'utf8'));
    delete meta.sources[0].role;
    delete meta.sources[0].short;
    meta.sources[1].year = '1993';
    meta.sources[1].primary = true;
    const impl = { library: 'Lib', language: 'Python', api: 'lib.rk4(f, y0, h)', url: 'https://example.org/docs', match: 'same' };
    meta.implementations = [
      { ...impl, url: 'http://example.org/docs' },
      { ...impl, match: 'variant' },
      impl, impl, impl,
    ];
    writeFileSync(path, YAML.stringify(meta));
    const { errors } = checkMethods(tmp, { coverage: false });
    for (const re of [
      /rk4: sources\[0\] needs role/,
      /rk4: sources\[0\] needs short/,
      /rk4: sources\[1\] needs year/,
      /rk4: meta\.yaml \/sources\/1 must NOT have additional properties/,
      /rk4: implementations lists 5 libraries; at most 4/,
      /rk4: implementations\[0\] url must be an https link/,
      /rk4: implementations\[1\] has match: variant and needs a note/,
    ]) assert.ok(has(errors, re), `expected an error matching ${re}\n${errors.join('\n')}`);
    assert.ok(errors.every((e) => e.startsWith('rk4: ')), errors.join('\n'));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('a method without an origin source is accepted silently', () => {
  // backward-euler and implicit-midpoint list only references; the check must not complain.
  const { errors } = checkMethods();
  assert.ok(!has(errors, /backward-euler|implicit-midpoint/), errors.join('\n'));
});

test('check enforces the rules for index entries', async () => {
  const { mkdtempSync, cpSync, readFileSync, writeFileSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const YAML = (await import('yaml')).default;
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-check-'));
  try {
    cpSync(join(ROOT, 'categories'), join(tmp, 'categories'), { recursive: true });
    cpSync(join(ROOT, 'methods'), join(tmp, 'methods'), { recursive: true });
    assert.deepEqual(checkMethods(tmp, { coverage: false }).errors, []);
    const dir = join(tmp, 'methods/wyckoff-transformer');
    const meta = YAML.parse(readFileSync(join(dir, 'meta.yaml'), 'utf8'));
    const repo = meta.upstream.repository;
    meta.upstream.guides[0].url = `${repo}/blob/main/README.md`;          // not pinned
    meta.evidence = [{ script: 'verify/x.py', checks: 'nothing at all here' }]; // not allowed for index
    writeFileSync(join(dir, 'meta.yaml'), YAML.stringify(meta));
    let skill = readFileSync(join(dir, 'SKILL.md'), 'utf8');
    skill = skill
      .replace('> **Index entry.**', '> **Note.**')                         // notice removed
      .replace(/(## When to use\n\n- [^\n]*?) \(\[paper\]\([^)]*\)\)/, '$1') // statement without a source
      .replace('## Key cautions\n', '## Key cautions\n\nIt is usually fast enough.\n\n- Works best on [main](' + repo + '/blob/main/README.md).\n')
      .replace('## Official guides', '```sh\npip install something\n```\n\n## Official guides');
    writeFileSync(join(dir, 'SKILL.md'), skill);
    const { errors } = checkMethods(tmp, { coverage: false });
    for (const re of [
      /index entry must not have evidence or runtime/,
      /upstream\.guides\[0\] must link to .*\/blob\/[0-9a-f]{40}\//,
      /must start its text with the notice/,
      /must not contain code blocks/,
      /"when to use": statement without a source link/,
      /"key cautions": only bulleted statements with sources/,
      /links into the repository without the reviewed commit: .*\/blob\/main\/README\.md/,
      /"key cautions": .*blob\/main\/README\.md is neither a source/,
      /"Official guides" does not link README/,
    ]) assert.ok(has(errors, re), `expected an error matching ${re}\n${errors.join('\n')}`);
    assert.ok(errors.every((e) => e.startsWith('wyckoff-transformer: ')), errors.join('\n'));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('category coverage reports an unexplained empty result and a question without help', async () => {
  const { categoryCoverage } = await import('../scripts/coverage.mjs');
  const category = {
    id: 'toy',
    features: [
      { id: 'a', question: 'A?', help: 'Decide from the data.', values: [{ id: 'x' }, { id: 'y' }] },
      { id: 'b', question: 'B?', values: [{ id: 'p' }, { id: 'q' }] },
    ],
    not_covered: [{ problem: 'b=q', instead: 'elsewhere', when: [{ b: ['q'] }] }],
  };
  const method = { id: 'm', categories: ['toy'], applicability: { toy: { requires: { a: ['x'] } } } };
  const { errors } = categoryCoverage(category, [method]);
  assert.ok(errors.some((e) => /feature "b" needs help/.test(e)), errors.join('; '));
  assert.ok(errors.some((e) => /1 of 4 distinct answer combinations .* a=y b=p/.test(e)), errors.join('; '));
  category.not_covered.push({ problem: 'a=y', instead: 'elsewhere', when: [{ a: ['y'] }] });
  category.features[1].help = 'Decide from the data.';
  assert.deepEqual(categoryCoverage(category, [method]).errors, []);
});

// A copy of the repository with a reproduction record on rk4, for the reproduction tests.
async function withReproduction(fn) {
  const { mkdtempSync, cpSync, readFileSync, writeFileSync, mkdirSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const YAML = (await import('yaml')).default;
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-repro-'));
  try {
    cpSync(join(ROOT, 'categories'), join(tmp, 'categories'), { recursive: true });
    cpSync(join(ROOT, 'methods'), join(tmp, 'methods'), { recursive: true });
    const dir = join(tmp, 'methods/rk4');
    mkdirSync(join(dir, 'reproduce'));
    writeFileSync(join(dir, 'reproduce/order.py'), '# /// script\n# requires-python = ">=3.11"\n# dependencies = ["torch==2.5.1"]\n# ///\nprint(4.0)\n');
    writeFileSync(join(dir, 'reproduce/order.py.lock'), 'version = 1\nrequires-python = ">=3.11"\n');
    writeFileSync(join(tmp, 'MAINTAINERS.yaml'), 'maintainers:\n  - github: maintainer\n');
    const metaPath = join(dir, 'meta.yaml');
    const base = YAML.parse(readFileSync(metaPath, 'utf8'));
    const write = (reproductions) => writeFileSync(metaPath, YAML.stringify({ ...base, reproductions }));
    // SKILL.md with or without the sentence that the result has not yet been reproduced.
    const skillPath = join(dir, 'SKILL.md');
    const skill = readFileSync(skillPath, 'utf8');
    const say = (sentence) => writeFileSync(skillPath, sentence ? `${skill}\n${sentence}\n` : skill);
    say(NOT_REPRODUCED);
    await fn({ tmp, dir, write, say, readFileSync, writeFileSync, join });
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

const NOT_REPRODUCED = 'The published convergence order of 4 has not yet been reproduced here.';

const RECORD = {
  id: 'order-four',
  claim: 'Observed convergence order on the test problem of the paper.',
  cites: 'Kutta 1901, Section 2',
  published: 4.0,
  accept: [3.9, 4.1],
  script: 'reproduce/order.py',
  data: 'generated in script',
};
const RUN = {
  by: 'someone',
  role: 'contributor',
  date: '2026-12-01',
  commit: 'a'.repeat(40),
  code_hash: '0'.repeat(64),
  seeds: [0, 1, 2],
  observed: [4.0, 4.02, 3.99],
  hardware: { cpu: 'Test CPU, 8 cores', ram_gb: 16, gpu: 'none' },
  minutes: 1,
  peak_memory_gb: { ram: 0.5, gpu: 0 },
};

test('code_hash is deterministic and covers reference/, the script and its lockfile', async () => {
  const { codeHash, codeHashFiles } = await import('../scripts/code-hash.mjs');
  const { createHash } = await import('node:crypto');
  await withReproduction(async ({ dir, readFileSync, writeFileSync, join }) => {
    const h = codeHash(dir, RECORD.script);
    assert.match(h, /^[0-9a-f]{64}$/);
    assert.equal(codeHash(dir, RECORD.script), h);
    // Independent computation from the definition.
    const files = codeHashFiles(dir, RECORD.script);
    assert.ok(files.includes('reference/rk4.py'), files.join(', '));
    assert.deepEqual(files.slice(-2), ['reproduce/order.py', 'reproduce/order.py.lock']);
    assert.ok(!files.some((f) => /^(verify|examples|checks)\//.test(f)));
    const sha = (b) => createHash('sha256').update(b).digest('hex');
    assert.equal(h, sha(files.map((f) => `${f}\0${sha(readFileSync(join(dir, f)))}\n`).join('')));
    // verify/ and checks/ are not part of it; reference/ and the lockfile are.
    const touch = (rel) => writeFileSync(join(dir, rel), `${readFileSync(join(dir, rel), 'utf8')}\n`);
    touch('verify/check_method.py');
    touch('checks/cases.json');
    assert.equal(codeHash(dir, RECORD.script), h);
    touch('reference/rk4.py');
    const h2 = codeHash(dir, RECORD.script);
    assert.notEqual(h2, h);
    touch('reproduce/order.py.lock');
    assert.notEqual(codeHash(dir, RECORD.script), h2);
  });
});

test('check derives the status of a reproduction: planned, reported, verified, stale', async () => {
  const { codeHash } = await import('../scripts/code-hash.mjs');
  await withReproduction(async ({ tmp, dir, write, readFileSync, writeFileSync, join }) => {
    const status = () => {
      const r = checkMethods(tmp, { coverage: false });
      assert.deepEqual(r.errors, []);
      return { status: r.reproductions.find((x) => x.method === 'rk4' && x.id === 'order-four')?.status, warnings: r.warnings };
    };
    write([RECORD]);
    assert.equal(status().status, 'planned');
    const hash = codeHash(dir, RECORD.script);
    const contributor = { ...RUN, code_hash: hash };
    write([{ ...RECORD, runs: [contributor] }]);
    assert.equal(status().status, 'reported');
    write([{ ...RECORD, runs: [contributor, { ...contributor, by: 'maintainer', role: 'maintainer', observed: [3.95, 4.05, 4.0] }] }]);
    assert.equal(status().status, 'verified');
    // A maintainer's run on older code does not verify the current code.
    write([{ ...RECORD, runs: [contributor, { ...contributor, by: 'maintainer', role: 'maintainer', code_hash: 'f'.repeat(64) }] }]);
    assert.equal(status().status, 'reported');
    // Changing the reference implementation makes every run stale: a warning, not an error.
    const ref = join(dir, 'reference/rk4.py');
    writeFileSync(ref, `${readFileSync(ref, 'utf8')}# changed\n`);
    const s = status();
    assert.equal(s.status, 'stale');
    assert.ok(has(s.warnings, /rk4: reproductions\[0\] "order-four" is stale: no run matches the current code_hash [0-9a-f]{64}/), s.warnings.join('\n'));
  });
});

test('a maintainer\'s run must be by someone listed in MAINTAINERS.yaml', async () => {
  const { codeHash } = await import('../scripts/code-hash.mjs');
  await withReproduction(async ({ tmp, dir, write, writeFileSync, join }) => {
    const run = { ...RUN, code_hash: codeHash(dir, RECORD.script), role: 'maintainer' };
    // The login matches without regard to case.
    write([{ ...RECORD, runs: [{ ...run, by: 'Maintainer' }] }]);
    let r = checkMethods(tmp, { coverage: false });
    assert.deepEqual(r.errors, []);
    assert.equal(r.reproductions.find((x) => x.id === 'order-four').status, 'verified');
    write([{ ...RECORD, runs: [{ ...run, by: 'someone' }, { ...run, by: 'someone', role: 'contributor' }] }]);
    ({ errors: r } = checkMethods(tmp, { coverage: false }));
    assert.deepEqual(r, ['rk4: reproductions[0] "order-four": runs[0] has role: maintainer, but "someone" is not listed in MAINTAINERS.yaml; use role: contributor']);
    // The file's shape is checked too.
    const file = join(tmp, 'MAINTAINERS.yaml');
    writeFileSync(file, 'maintainers:\n  - github: maintainer\n  - github: MAINTAINER\n  - github: "-bad"\n  - {github: x, name: X}\nowners: []\n');
    ({ errors: r } = checkMethods(tmp, { coverage: false }));
    for (const re of [
      /^MAINTAINERS\.yaml: unknown key "owners"/,
      /^MAINTAINERS\.yaml: maintainers\[1\]: "MAINTAINER" is listed twice/,
      /^MAINTAINERS\.yaml: maintainers\[2\]: github "-bad" is not a GitHub login/,
      /^MAINTAINERS\.yaml: maintainers\[3\]: unknown key "name"/,
    ]) assert.ok(has(r, re), `expected an error matching ${re}\n${r.join('\n')}`);
    writeFileSync(file, 'maintainers: []\n');
    assert.ok(has(checkMethods(tmp, { coverage: false }).errors, /MAINTAINERS\.yaml: "maintainers" must be a non-empty list/));
  });
});

test('SKILL.md must say when a reproduction is planned or reported, and drop it once verified', async () => {
  const { codeHash } = await import('../scripts/code-hash.mjs');
  await withReproduction(async ({ tmp, dir, write, say, readFileSync, writeFileSync, join }) => {
    const run = { ...RUN, code_hash: codeHash(dir, RECORD.script) };
    const check = () => checkMethods(tmp, { coverage: false });
    const outdated = /rk4: SKILL\.md says a result has "not yet been reproduced", but every reproduction is verified; remove the outdated sentence/;
    // Planned or reported without the sentence: an error naming the reproduction and what to write.
    say(null);
    for (const [status, runs] of [['planned', undefined], ['reported', [run]]]) {
      write([{ ...RECORD, runs }]);
      assert.deepEqual(check().errors, [`rk4: reproductions[0] "order-four" is ${status}: SKILL.md must say that its result has "not yet been reproduced" here, for example: "The published value of 4 (Kutta 1901, Section 2) has not yet been reproduced here."`]);
    }
    // The phrase matches without regard to case or line breaks.
    say('The order NOT YET\nbeen reproduced, says this test.');
    assert.deepEqual(check().errors, []);
    // Stale: a warning that also asks for the sentence.
    write([{ ...RECORD, runs: [{ ...run, code_hash: 'f'.repeat(64) }] }]);
    let r = check();
    assert.deepEqual(r.errors, []);
    assert.ok(has(r.warnings, /"order-four" is stale: .*; run it again, and until then say in SKILL\.md that the result has not yet been reproduced for the current code/), r.warnings.join('\n'));
    // Verified: the sentence is outdated, a warning.
    write([{ ...RECORD, runs: [{ ...run, by: 'maintainer', role: 'maintainer' }] }]);
    r = check();
    assert.deepEqual(r.errors, []);
    assert.ok(has(r.warnings, outdated), r.warnings.join('\n'));
    say(null);
    assert.ok(!has(check().warnings, outdated));
    // One verified and one planned: the sentence is still needed.
    write([{ ...RECORD, runs: [{ ...run, by: 'maintainer', role: 'maintainer' }] }, { ...RECORD, id: 'order-again' }]);
    assert.ok(has(check().errors, /"order-again" is planned: SKILL\.md must say/));
  });
});

test('check rejects a run outside accept, too few seeds and observed values that do not match the seeds', async () => {
  await withReproduction(async ({ tmp, write }) => {
    write([{ ...RECORD, runs: [
      { ...RUN, observed: [3.5, 3.6, 3.7] },
      { ...RUN, seeds: [0, 1], observed: [4.0, 4.0] },
      { ...RUN, observed: [4.0, 4.0] },
    ] }]);
    let { errors } = checkMethods(tmp, { coverage: false });
    for (const re of [
      /rk4: reproductions\[0\] "order-four": runs\[0\] mean 3\.6 over 3 seed\(s\) is outside accept \[3\.9, 4\.1\]/,
      /rk4: reproductions\[0\] "order-four": runs\[1\] has 2 seed\(s\); at least 3/,
      /rk4: reproductions\[0\] "order-four": runs\[2\] has 2 observed value\(s\) for 3 seed\(s\)/,
    ]) assert.ok(has(errors, re), `expected an error matching ${re}\n${errors.join('\n')}`);
    assert.equal(errors.length, 3, errors.join('\n'));
    // More seeds can be required; the range must be ordered; a script needs its lockfile; no stray files.
    write([{ ...RECORD, seeds: 5, accept: [4.1, 3.9], runs: [RUN] }, { ...RECORD, id: 'no-lock', script: 'reproduce/missing.py' }]);
    ({ errors } = checkMethods(tmp, { coverage: false }));
    for (const re of [
      /"order-four": accept \[4\.1, 3\.9\] must have low <= high/,
      /"order-four": runs\[0\] has 3 seed\(s\); at least 5/,
      /"no-lock": reproduce\/missing\.py does not exist/,
    ]) assert.ok(has(errors, re), `expected an error matching ${re}\n${errors.join('\n')}`);
    write([]);
    ({ errors } = checkMethods(tmp, { coverage: false }));
    assert.ok(has(errors, /rk4: reproduce\/order\.py does not belong to a script listed under reproductions/), errors.join('\n'));
    assert.ok(has(errors, /rk4: reproduce\/order\.py\.lock does not belong/), errors.join('\n'));
    // The schema checks the record's fields.
    write([{ ...RECORD, data: { url: 'http://example.org/x', sha256: 'abc', license: 'CC-BY-4.0' }, runs: [{ ...RUN, role: 'reviewer' }] }]);
    ({ errors } = checkMethods(tmp, { coverage: false }));
    assert.ok(has(errors, /rk4: meta\.yaml \/reproductions\/0\/data/), errors.join('\n'));
    assert.ok(has(errors, /rk4: meta\.yaml \/reproductions\/0\/runs\/0\/role/), errors.join('\n'));
  });
});

test('reproduction status rules', async () => {
  const { reproductionStatus, reproductionErrors, runMean } = await import('../lib/reproductions.mjs');
  const h = 'c'.repeat(64);
  const run = { ...RUN, code_hash: h };
  assert.equal(runMean(run), (4.0 + 4.02 + 3.99) / 3);
  assert.equal(reproductionStatus(RECORD, h), 'planned');
  assert.equal(reproductionStatus({ ...RECORD, runs: [] }, h), 'planned');
  assert.equal(reproductionStatus({ ...RECORD, runs: [run] }, h), 'reported');
  assert.equal(reproductionStatus({ ...RECORD, runs: [run, { ...run, role: 'maintainer' }] }, h), 'verified');
  assert.equal(reproductionStatus({ ...RECORD, runs: [{ ...run, role: 'maintainer' }] }, 'd'.repeat(64)), 'stale');
  // A run that does not count never sets the status.
  assert.equal(reproductionStatus({ ...RECORD, runs: [run, { ...run, role: 'maintainer', observed: [5, 5, 5] }] }, h), 'reported');
  assert.deepEqual(reproductionErrors({ ...RECORD, runs: [run] }), []);
  // The bounds are inclusive.
  assert.deepEqual(reproductionErrors({ ...RECORD, runs: [{ ...run, observed: [3.9, 3.9, 3.9] }] }), []);
});

test('the commented reproductions example in templates/meta.yaml has the schema\'s fields', async () => {
  const { readFileSync } = await import('node:fs');
  const YAML = (await import('yaml')).default;
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const text = readFileSync(join(ROOT, 'templates/meta.yaml'), 'utf8');
  const block = text.slice(text.indexOf('# reproductions:'), text.indexOf('\nmaintainers:'));
  const [rep] = YAML.parse(block.split('\n').map((l) => l.replace(/^# ?/, '')).join('\n')).reproductions;
  const item = JSON.parse(readFileSync(join(ROOT, 'schema/meta.schema.json'), 'utf8')).properties.reproductions.items;
  const keys = (obj, schema) => {
    assert.deepEqual(Object.keys(obj).filter((k) => !(k in schema.properties)), []);
    for (const k of schema.required) assert.ok(k in obj, `missing ${k}`);
  };
  keys(rep, item);
  const run = item.properties.runs.items;
  keys(rep.runs[0], run);
  keys(rep.runs[0].hardware, run.properties.hardware);
  keys(rep.runs[0].peak_memory_gb, run.properties.peak_memory_gb);
});

test('prefetch collects tier-1 dependencies and skips reproduce/ and rejected scripts', async () => {
  const { prefetchList } = await import('../scripts/prefetch.mjs');
  await withReproduction(async ({ tmp, dir, readFileSync, writeFileSync, join }) => {
    const only = new Set(['rk4']);
    assert.deepEqual(prefetchList(tmp, only), { scripts: [], errors: [] });
    const pin = (rel, dep) => {
      const p = join(dir, rel);
      writeFileSync(p, readFileSync(p, 'utf8').replace('# dependencies = []', `# dependencies = ["${dep}"]`));
    };
    pin('verify/check_method.py', 'numpy==2.3.5');
    pin('verify/check_negative.py', 'numpy==2.3.5');
    pin('verify/check_cases.py', 'scipy==1.16.3');
    const { scripts, errors } = prefetchList(tmp, only);
    assert.deepEqual(scripts.map((s) => `${s.id}/${s.script}`), ['rk4/verify/check_method.py']);
    assert.deepEqual(scripts[0].dependencies, ['numpy==2.3.5']);
    assert.ok(has(errors, /rk4\/verify\/check_cases\.py: dependency "scipy==1\.16\.3" is not allowed outside reproduce\/.*; not fetched/), errors.join('\n'));
  });
});
