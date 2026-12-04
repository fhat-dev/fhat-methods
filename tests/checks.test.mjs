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
