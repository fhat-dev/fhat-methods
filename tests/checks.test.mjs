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
