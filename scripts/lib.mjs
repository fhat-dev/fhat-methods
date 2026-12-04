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

/**
 * The PEP 723 `script` block of a Python file, read just far enough for the checks:
 * { keys, dependencies } with keys as dotted names (`tool.uv.sources`), or { error }.
 * Returns null when the file has no block.
 */
export function scriptMetadata(text) {
  const m = /^# \/\/\/ script[ \t]*\r?\n((?:#(?:[ \t][^\n]*)?\r?\n)*?)# \/\/\/[ \t]*\r?$/m.exec(text);
  if (!m) return null;
  const lines = m[1].split(/\r?\n/).map((l) => l.replace(/^# ?/, ''));
  const keys = [];
  let table = '';
  let dependencies = null;
  for (let n = 0; n < lines.length; n++) {
    const line = lines[n].trim();
    if (!line || line.startsWith('#')) continue;
    const header = /^\[\[?\s*([A-Za-z0-9_.-]+)\s*\]\]?\s*(#.*)?$/.exec(line);
    if (header) { table = `${header[1]}.`; continue; }
    const kv = /^([A-Za-z0-9_-]+)\s*=\s*(.*)$/.exec(line);
    if (!kv) return { error: `cannot read PEP 723 line "${line}"` };
    let value = kv[2];
    let parsed = scanValue(value);
    while (parsed.depth > 0 && n + 1 < lines.length) { value += `\n${lines[++n]}`; parsed = scanValue(value); }
    if (parsed.depth !== 0 || parsed.error) return { error: `cannot read PEP 723 value of ${table}${kv[1]}` };
    keys.push(`${table}${kv[1]}`);
    if (!table && kv[1] === 'dependencies') {
      if (!value.trim().startsWith('[')) return { error: 'PEP 723 dependencies must be a list' };
      dependencies = parsed.strings;
    }
  }
  return { keys, dependencies: dependencies ?? [] };
}

// Bracket depth and string literals of a TOML value, ignoring comments.
function scanValue(value) {
  const strings = [];
  let depth = 0;
  for (let i = 0; i < value.length; i++) {
    const c = value[i];
    if (c === '#') { const nl = value.indexOf('\n', i); if (nl < 0) break; i = nl; continue; }
    if (c === '[') depth += 1;
    else if (c === ']') depth -= 1;
    else if (c === '"' || c === "'") {
      let s = '';
      let j = i + 1;
      for (; j < value.length && value[j] !== c; j++) {
        if (value[j] === '\n') return { depth, strings, error: true };
        if (c === '"' && value[j] === '\\') j += 1;
        s += value[j];
      }
      if (j >= value.length) return { depth, strings, error: true };
      strings.push(s);
      i = j;
    }
  }
  return { depth, strings };
}
