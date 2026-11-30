// Validate every method: meta.yaml against the schema, SKILL.md front matter and
// required sections, cross references, and the files a full skill must have.
// Usage: node scripts/check.mjs [root]
import { readFileSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';
import { pathToFileURL } from 'node:url';
import Ajv2020 from 'ajv/dist/2020.js';
import { ROOT, methodDirs, parseFrontMatter, readYaml, listFiles, report } from './lib.mjs';

const SCHEMA_VERSION = 1;
const NAME_RE = /^[a-z0-9]+(-[a-z0-9]+)*$/;
const REQUIRED_HEADINGS = [/^##\s+(\d+\.\s+)?when to use\b/im, /^##\s+(\d+\.\s+)?when not to use\b/im];

export function checkMethods(root = ROOT) {
  const schema = JSON.parse(readFileSync(join(ROOT, 'schema/meta.schema.json'), 'utf8'));
  const validate = new Ajv2020({ allErrors: true, strict: true, strictRequired: false, allowUnionTypes: true }).compile(schema);
  const errors = [];
  const methods = methodDirs(root);
  const ids = new Set(methods.map((m) => m.id));

  for (const { id, dir } of methods) {
    const err = (msg) => errors.push(`${id}: ${msg}`);
    const metaPath = join(dir, 'meta.yaml');
    const skillPath = join(dir, 'SKILL.md');
    if (!existsSync(metaPath)) { err('missing meta.yaml'); continue; }
    if (!existsSync(skillPath)) { err('missing SKILL.md'); continue; }

    let meta;
    try { meta = readYaml(metaPath); } catch (e) { err(`meta.yaml is not valid YAML: ${e.message}`); continue; }
    if (meta?.schema_version !== SCHEMA_VERSION) {
      err(`schema_version is ${meta?.schema_version}, expected ${SCHEMA_VERSION}; run the migration script in scripts/migrate/`);
      continue;
    }
    if (!validate(meta)) {
      for (const e of validate.errors) err(`meta.yaml ${e.instancePath || '/'} ${e.message}${e.params?.allowedValues ? ` (${e.params.allowedValues.join(', ')})` : ''}`);
    }
    if (meta.id !== id) err(`meta.yaml id "${meta.id}" does not match folder name`);

    let front;
    try { front = parseFrontMatter(readFileSync(skillPath, 'utf8')); } catch (e) { err(`SKILL.md front matter is not valid YAML: ${e.message}`); continue; }
    const { data, body } = front;
    if (!data) { err('SKILL.md has no front matter'); continue; }
    if (data.name !== id) err(`SKILL.md name "${data.name}" does not match folder name`);
    if (typeof data.name !== 'string' || !NAME_RE.test(data.name) || data.name.length > 64) err('SKILL.md name must be lowercase-hyphen, at most 64 characters');
    if (typeof data.description !== 'string' || !data.description.trim()) err('SKILL.md description is empty');
    else if (data.description.length > 1024) err(`SKILL.md description is ${data.description.length} characters; at most 1024`);
    for (const re of REQUIRED_HEADINGS) if (!re.test(body)) err(`SKILL.md is missing a section matching ${re}`);

    for (const ref of [...(meta.related ?? []), ...(meta.supersedes ? [meta.supersedes] : [])]) {
      if (ref === id) err('a method cannot reference itself');
      else if (!ids.has(ref)) err(`references unknown method "${ref}"`);
    }
    if (meta.sources && !meta.sources.some((s) => s.primary)) err('no source is marked primary: true');

    const files = listFiles(dir);
    if (meta.level === 'full') {
      for (const sub of ['reference/', 'examples/', 'verify/', 'checks/']) {
        if (!files.some((f) => f.startsWith(sub))) err(`full skill has no ${sub} files`);
      }
      for (const ev of meta.evidence ?? []) if (!files.includes(ev.script)) err(`evidence script ${ev.script} does not exist`);
      for (const f of files.filter((f) => /^verify\/[^/]+\.py$/.test(f))) {
        if (!(meta.evidence ?? []).some((ev) => ev.script === f)) err(`${f} is not listed under evidence`);
      }
      for (const f of files.filter((f) => /^examples\/[^/]+\.py$/.test(f))) {
        const expected = f.replace(/\.py$/, '.expected.txt');
        if (!files.includes(expected)) err(`${f} has no ${basename(expected)}`);
      }
      if (!files.includes('checks/cases.json')) err('full skill has no checks/cases.json (fixed cases for checking a port)');
      else {
        let cases;
        try { cases = JSON.parse(readFileSync(join(dir, 'checks/cases.json'), 'utf8')); } catch (e) { err(`checks/cases.json is not valid JSON: ${e.message}`); }
        if (cases) {
          if (cases.format !== 1) err('checks/cases.json format must be 1');
          if (cases.method !== id) err(`checks/cases.json method "${cases.method}" does not match folder name`);
          if (cases.version !== meta.version) err(`checks/cases.json version "${cases.version}" does not match meta.yaml version "${meta.version}"`);
          if (typeof cases.interface !== 'string' || !cases.interface.trim()) err('checks/cases.json needs an "interface" description');
          if (!Array.isArray(cases.cases) || cases.cases.length === 0) err('checks/cases.json has no cases');
          else cases.cases.forEach((c, i) => {
            if (c?.expected === undefined || typeof c?.tol !== 'number') err(`checks/cases.json case ${i} needs "expected" and a numeric "tol"`);
          });
        }
      }
    } else if (files.some((f) => /^(reference|examples|verify|checks)\//.test(f))) {
      err('stub has code folders; set level: full or remove them');
    }
  }
  // categories.yaml: one entry per category in the schema, each with label, description and not_covered.
  const catPath = join(root, 'categories.yaml');
  if (!existsSync(catPath)) errors.push('categories.yaml is missing');
  else {
    const cats = readYaml(catPath) ?? {};
    const allowed = schema.properties.category.enum;
    for (const key of allowed) if (!cats[key]) errors.push(`categories.yaml: missing category "${key}"`);
    for (const [key, c] of Object.entries(cats)) {
      if (!allowed.includes(key)) errors.push(`categories.yaml: "${key}" is not in the schema's category enum`);
      if (typeof c?.label !== 'string' || typeof c?.description !== 'string') errors.push(`categories.yaml: "${key}" needs label and description`);
      if (!Array.isArray(c?.not_covered) || c.not_covered.some((n) => typeof n?.problem !== 'string' || typeof n?.instead !== 'string')) {
        errors.push(`categories.yaml: "${key}" needs a not_covered list of { problem, instead }`);
      }
    }
  }
  return { errors, count: methods.length };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { errors, count } = checkMethods(process.argv[2] ?? ROOT);
  report(`check (${count} methods)`, errors);
}
