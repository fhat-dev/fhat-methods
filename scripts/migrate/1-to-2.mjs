// Migrate every methods/<id>/meta.yaml from schema_version 1 to 2.
//   category: x            -> categories: [x]
//   attributes: {...}      -> attributes: { x: {...} }
//   (new) applicability    -> { x: {} }   to be filled in by the method's author
//   (new) examples         -> []          to be filled in by the method's author
// Comments and key order are kept. Usage: node scripts/migrate/1-to-2.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import YAML from 'yaml';
import { methodDirs } from '../lib.mjs';

for (const { id, dir } of methodDirs()) {
  const path = join(dir, 'meta.yaml');
  const doc = YAML.parseDocument(readFileSync(path, 'utf8'));
  if (doc.get('schema_version') !== 1) { console.log(`skip ${id}: schema_version ${doc.get('schema_version')}`); continue; }
  const category = doc.get('category');
  const attributes = doc.get('attributes');
  doc.set('schema_version', 2);
  doc.delete('category');
  doc.set('categories', doc.createNode([category], { flow: true }));
  doc.set('attributes', doc.createNode({ [category]: attributes.toJSON() }));
  doc.set('applicability', doc.createNode({ [category]: {} }));
  doc.set('examples', doc.createNode([]));
  writeFileSync(path, doc.toString({ lineWidth: 0 }));
  console.log(`migrated ${id}`);
}
