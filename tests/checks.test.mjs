// Self-tests: the checks must accept this repository and reject the fixtures.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { checkMethods } from '../scripts/check.mjs';
import { scanMethods } from '../scripts/scan.mjs';

const BAD = fileURLToPath(new URL('./fixtures/bad', import.meta.url));
const has = (list, re) => list.some((e) => re.test(e));

test('the repository passes check and scan', () => {
  assert.deepEqual(checkMethods().errors, []);
  assert.deepEqual(scanMethods().errors, []);
});

test('check rejects an invalid meta.yaml and SKILL.md', () => {
  const { errors } = checkMethods(BAD);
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
    const { errors } = checkMethods(tmp);
    assert.ok(errors.some((e) => /rk4: examples\[0\] should fit, but it is excluded \(excludes stiff=decaying\)/.test(e)), errors.join('\n'));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('check validates only_with on category features and guide text', async () => {
  const { mkdtempSync, cpSync, readFileSync, writeFileSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const YAML = (await import('yaml')).default;
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-check-'));
  try {
    cpSync(join(ROOT, 'categories'), join(tmp, 'categories'), { recursive: true });
    cpSync(join(ROOT, 'methods'), join(tmp, 'methods'), { recursive: true });
    assert.deepEqual(checkMethods(tmp).errors, []);
    // A guide block for a method of this category is accepted.
    const catPath = join(tmp, 'categories/time-integration.yaml');
    const cat = readFileSync(catPath, 'utf8');
    const anchor = 'solver does. ';
    assert.ok(cat.includes(anchor));
    writeFileSync(catPath, cat.replace(anchor, `${anchor}<!-- only_with: learned-rk -->Text for learned RK only. <!-- /only_with -->`));
    assert.deepEqual(checkMethods(tmp).errors, []);
    // Another method may not use a feature that a build can drop.
    const metaPath = join(tmp, 'methods/rk4/meta.yaml');
    const meta = YAML.parse(readFileSync(metaPath, 'utf8'));
    meta.applicability['time-integration'].good_for.ode_family_reuse = ['no'];
    writeFileSync(metaPath, YAML.stringify(meta));
    // Unknown method in only_with, an unknown method in a guide block, and an unclosed
    // guide block (at the end of the guide, after any block the category already has).
    const end = 'Radau IIA solvers).';
    assert.ok(cat.includes(end));
    writeFileSync(catPath, cat
      .replace('only_with: [learned-rk]', 'only_with: [learned-rk, no-such-method]')
      .replace(anchor, `${anchor}<!-- only_with: no-such-method -->Text. <!-- /only_with -->`)
      .replace(end, `${end} <!-- only_with: learned-rk -->Unclosed.`));
    const { errors } = checkMethods(tmp);
    assert.ok(errors.some((e) => /rk4: uses feature "ode_family_reuse", which is only_with learned-rk/.test(e)), errors.join('\n'));
    assert.ok(errors.some((e) => /feature "ode_family_reuse" only_with lists "no-such-method"/.test(e)), errors.join('\n'));
    assert.ok(errors.some((e) => /guide only_with lists "no-such-method"/.test(e)), errors.join('\n'));
    assert.ok(errors.some((e) => /only_with markers must come in pairs/.test(e)), errors.join('\n'));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('check validates only_with for processed-dkd-meal: its feature and its guide block', async () => {
  const { mkdtempSync, cpSync, readFileSync, writeFileSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const YAML = (await import('yaml')).default;
  const ROOT = fileURLToPath(new URL('..', import.meta.url));
  const tmp = mkdtempSync(join(tmpdir(), 'fhat-check-'));
  try {
    cpSync(join(ROOT, 'categories'), join(tmp, 'categories'), { recursive: true });
    cpSync(join(ROOT, 'methods'), join(tmp, 'methods'), { recursive: true });
    assert.deepEqual(checkMethods(tmp).errors, []);
    // Another method may not use a feature that a build can drop.
    const metaPath = join(tmp, 'methods/rk4/meta.yaml');
    const meta = YAML.parse(readFileSync(metaPath, 'utf8'));
    meta.applicability['time-integration'].good_for.force_source = ['given'];
    writeFileSync(metaPath, YAML.stringify(meta));
    // Unknown method in only_with, and an unclosed guide block.
    const catPath = join(tmp, 'categories/time-integration.yaml');
    writeFileSync(catPath, readFileSync(catPath, 'utf8')
      .replace('only_with: [ processed-dkd-meal ]', 'only_with: [ processed-dkd-meal, no-such-method ]')
      .replace('<!-- /only_with -->', ''));
    const { errors } = checkMethods(tmp);
    assert.ok(errors.some((e) => /rk4: uses feature "force_source", which is only_with processed-dkd-meal/.test(e)), errors.join('\n'));
    assert.ok(errors.some((e) => /feature "force_source" only_with lists "no-such-method"/.test(e)), errors.join('\n'));
    assert.ok(errors.some((e) => /only_with markers must come in pairs/.test(e)), errors.join('\n'));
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
    const { errors } = checkMethods(tmp);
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
    const { errors } = checkMethods(tmp);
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
    assert.deepEqual(checkMethods(tmp).errors, []);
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
    const { errors } = checkMethods(tmp);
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
