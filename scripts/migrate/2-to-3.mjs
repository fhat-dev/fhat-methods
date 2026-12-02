// Migrate every methods/<id>/meta.yaml from schema_version 2 to 3, and every
// categories/<id>.yaml from format 1 to 2.
//   schema_version: 2      -> schema_version: 3   (status draft no longer exists)
//   format: 1              -> format: 2           (only_with no longer exists)
// Drafts live on their own branches, not on main, so there is nothing to convert: the script
// refuses, without changing any file, when a method has status: draft or a category has an
// only_with question or an <!-- only_with --> guide passage. Decide by hand: a method that is
// not ready goes to its own branch (with the questions and guide text that belong to it), and
// a method or text that stays gets status: published or loses its only_with marker.
// Only the version line changes; comments and formatting are kept.
// Usage: node scripts/migrate/2-to-3.mjs [root]
import { readFileSync, writeFileSync, readdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import YAML from 'yaml';
import { ROOT, methodDirs } from '../lib.mjs';

const WHY = 'drafts live on their own branches, not on main (see CONTRIBUTING.md)';

/** Returns { errors, changes }; writes nothing when there are errors. */
export function migrate(root = ROOT) {
  const errors = [];
  const changes = [];   // { path, text, label }
  for (const { id, dir } of methodDirs(root)) {
    const path = join(dir, 'meta.yaml');
    const text = readFileSync(path, 'utf8');
    const meta = YAML.parse(text);
    if (meta?.schema_version !== 2) { console.log(`skip ${id}: schema_version ${meta?.schema_version}`); continue; }
    if (meta.status === 'draft') {
      errors.push(`${id}: status: draft. ${WHY}: move the method to its own branch, or set status: published if it is ready to be published`);
      continue;
    }
    const next = text.replace(/^schema_version:[ \t]*2[ \t]*(#.*)?$/m, (line) => line.replace('2', '3'));
    if (next === text) { errors.push(`${id}: cannot find the line "schema_version: 2" in meta.yaml; change it by hand`); continue; }
    changes.push({ path, text: next, label: `methods/${id}` });
  }
  const cdir = join(root, 'categories');
  for (const file of existsSync(cdir) ? readdirSync(cdir).filter((f) => f.endsWith('.yaml')).sort() : []) {
    const path = join(cdir, file);
    const text = readFileSync(path, 'utf8');
    const c = YAML.parse(text);
    if (c?.format !== 1) { console.log(`skip categories/${file}: format ${c?.format}`); continue; }
    const before = errors.length;
    for (const f of c.features ?? []) {
      if (f?.only_with !== undefined) errors.push(`categories/${file}: feature "${f.id}" has only_with: ${JSON.stringify(f.only_with)}. ${WHY}: move the question to the branch of the method it belongs to, or delete the only_with line if it stays on main`);
    }
    if (typeof c.guide === 'string' && /<!--\s*\/?\s*only_with\b/.test(c.guide)) errors.push(`categories/${file}: the guide has <!-- only_with --> passages. ${WHY}: move each passage to the branch of the method it belongs to, or delete the markers if the text stays on main`);
    if (errors.length > before) continue;
    const next = text.replace(/^format:[ \t]*1[ \t]*(#.*)?$/m, (line) => line.replace('1', '2'));
    if (next === text) { errors.push(`categories/${file}: cannot find the line "format: 1"; change it by hand`); continue; }
    changes.push({ path, text: next, label: `categories/${file}` });
  }
  return { errors, changes };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { errors, changes } = migrate(process.argv[2] ?? ROOT);
  if (errors.length) {
    for (const e of errors) console.log(`error: ${e}`);
    console.log(`migrate 2-to-3: ${errors.length} error(s); no file was changed`);
    process.exit(1);
  }
  for (const c of changes) { writeFileSync(c.path, c.text); console.log(`migrated ${c.label}`); }
  console.log(`migrate 2-to-3: ${changes.length} file(s) migrated`);
}
