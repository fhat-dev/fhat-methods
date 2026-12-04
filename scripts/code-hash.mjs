// code_hash of a reproduction: a SHA-256 over the files that determine its result, so that
// `npm run check` can tell when a recorded run no longer matches the code.
//
// Files: everything under reference/ and checks/, plus the reproduction script and its
// lockfile (<script>.lock), as paths relative to the method folder with "/" separators.
// .DS_Store and __pycache__ are skipped, as everywhere in the checks; nothing else is
// normalised (no line-ending or whitespace changes). Paths are sorted by their UTF-8 bytes.
// The hash is the SHA-256, in lowercase hex, of the concatenation of one line per file:
//   <path> NUL <SHA-256 of the file's bytes, lowercase hex> LF
//
// Usage: npm run repro-hash -- <method-id> <reproduction-id>
import { readFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { ROOT, listFiles, readYaml } from './lib.mjs';

export const CODE_DIRS = ['reference', 'checks'];

const sha256 = (data) => createHash('sha256').update(data).digest('hex');

/** The files hashed for the reproduction script `script` of the method in `dir`, in hash order. */
export function codeHashFiles(dir, script) {
  const files = [];
  for (const sub of CODE_DIRS) if (existsSync(join(dir, sub))) files.push(...listFiles(join(dir, sub), sub));
  for (const f of [script, `${script}.lock`]) {
    if (!existsSync(join(dir, f))) throw new Error(`${f} does not exist`);
    files.push(f);
  }
  return files.sort((a, b) => Buffer.compare(Buffer.from(a, 'utf8'), Buffer.from(b, 'utf8')));
}

/** code_hash of the reproduction script `script` (e.g. reproduce/burgers.py) of the method in `dir`. */
export function codeHash(dir, script) {
  const lines = codeHashFiles(dir, script).map((f) => `${f}\0${sha256(readFileSync(join(dir, f)))}\n`);
  return sha256(Buffer.from(lines.join(''), 'utf8'));
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [methodId, reproId] = process.argv.slice(2);
  if (!methodId || !reproId) {
    console.log('usage: npm run repro-hash -- <method-id> <reproduction-id>');
    process.exit(1);
  }
  const dir = join(ROOT, 'methods', methodId);
  const rep = existsSync(join(dir, 'meta.yaml')) ? (readYaml(join(dir, 'meta.yaml'))?.reproductions ?? []).find((r) => r?.id === reproId) : null;
  if (!rep) {
    console.log(`error: methods/${methodId}/meta.yaml has no reproduction "${reproId}"`);
    process.exit(1);
  }
  try {
    console.log(codeHash(dir, rep.script));
  } catch (e) {
    console.log(`error: ${methodId}: ${e.message}`);
    process.exit(1);
  }
}
