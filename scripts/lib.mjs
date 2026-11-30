// Shared helpers for the repository checks.
import { readdirSync, readFileSync, statSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import YAML from 'yaml';

export const ROOT = fileURLToPath(new URL('..', import.meta.url));

/** Method folders under `<root>/methods`, sorted. */
export function methodDirs(root = ROOT) {
  const base = join(root, 'methods');
  if (!existsSync(base)) return [];
  return readdirSync(base)
    .filter((name) => !name.startsWith('.') && statSync(join(base, name)).isDirectory())
    .sort()
    .map((name) => ({ id: name, dir: join(base, name) }));
}

/** Split a Markdown file into YAML front matter and body. */
export function parseFrontMatter(text) {
  const match = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/.exec(text);
  if (!match) return { data: null, body: text };
  return { data: YAML.parse(match[1]), body: match[2] };
}

export function readYaml(path) {
  return YAML.parse(readFileSync(path, 'utf8'));
}

/** All files below `dir`, as paths relative to it, sorted. */
export function listFiles(dir, prefix = '') {
  const out = [];
  for (const name of readdirSync(dir).sort()) {
    if (name === '.DS_Store' || name === '__pycache__') continue;
    const rel = prefix ? `${prefix}/${name}` : name;
    const full = join(dir, name);
    if (statSync(full).isDirectory()) out.push(...listFiles(full, rel));
    else out.push(rel);
  }
  return out;
}

/** Print problems and set the exit code. Returns true when there were errors. */
export function report(label, errors, warnings = []) {
  for (const w of warnings) console.log(`warning: ${w}`);
  for (const e of errors) console.log(`error: ${e}`);
  console.log(`${label}: ${errors.length} error(s), ${warnings.length} warning(s)`);
  if (errors.length) process.exitCode = 1;
  return errors.length > 0;
}
