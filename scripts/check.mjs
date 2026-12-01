// Validate the category files and every method: meta.yaml against the schema and
// its categories' attribute definitions and problem forms, SKILL.md front matter and
// required sections, cross references, the files a full skill must have, and the
// method's examples run through the selection rules in lib/select.mjs.
// Usage: node scripts/check.mjs [root]
import { readFileSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';
import { readdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import Ajv2020 from 'ajv/dist/2020.js';
import { ROOT, methodDirs, parseFrontMatter, readYaml, listFiles, report } from './lib.mjs';
import { selectMethods, checkFeatures, checkApplicability } from '../lib/select.mjs';
import { attributeErrors } from '../lib/attributes.mjs';

const SCHEMA_VERSION = 2;
const CATEGORY_FORMAT = 1;
const ATTRIBUTE_TYPES = ['boolean', 'order', 'count', 'enum', 'list', 'text'];
const ONLY_WITH_BLOCK = /<!-- only_with: ([^>]*?) -->[\s\S]*?<!-- \/only_with -->/g;
const isIdList = (ids) => Array.isArray(ids) && ids.length > 0 && new Set(ids).size === ids.length
  && ids.every((id) => typeof id === 'string' && /^[a-z0-9]+(-[a-z0-9]+)*$/.test(id));

/** Read and validate categories/<id>.yaml. Returns { categories, errors }. */
export function loadCategories(root = ROOT) {
  const errors = [];
  const categories = {};
  const dir = join(root, 'categories');
  if (!existsSync(dir)) return { categories, errors: ['categories/ is missing'] };
  for (const file of readdirSync(dir).filter((f) => f.endsWith('.yaml')).sort()) {
    const id = file.replace(/\.yaml$/, '');
    const err = (m) => errors.push(`categories/${file}: ${m}`);
    let c;
    try { c = readYaml(join(dir, file)); } catch (e) { err(`not valid YAML: ${e.message}`); continue; }
    if (c?.format !== CATEGORY_FORMAT) { err(`format must be ${CATEGORY_FORMAT}`); continue; }
    if (c.id !== id) err(`id "${c.id}" does not match the file name`);
    for (const k of ['label', 'description', 'guide']) if (typeof c[k] !== 'string' || !c[k].trim()) err(`needs ${k}`);
    if (!Array.isArray(c.attributes) || !c.attributes.length) err('needs attributes');
    for (const a of c.attributes ?? []) {
      if (!a?.id || !a?.label || !ATTRIBUTE_TYPES.includes(a.type)) err(`attribute ${JSON.stringify(a?.id)} needs id, label and a type in ${ATTRIBUTE_TYPES.join(', ')}`);
      if ((a.type === 'enum' || a.type === 'list') && !(Array.isArray(a.values) && a.values.length)) err(`attribute "${a.id}" needs values`);
      if (a.spec !== undefined && (typeof a.spec?.label !== 'string' || typeof a.spec?.format !== 'string')) err(`attribute "${a.id}": spec needs label and format`);
      // A value that may be "varies" needs labels for display and a text attribute for the reason.
      if (a.varies_label !== undefined || a.varies_note !== undefined || a.fact_varies !== undefined) {
        const note = (c.attributes ?? []).find((x) => x.id === a.varies_note);
        if (typeof a.varies_label !== 'string' || !note || note.type !== 'text' || note.required !== false) err(`attribute "${a.id}": varies needs varies_label and varies_note naming an optional text attribute`);
      }
    }
    if (c.tie_break && !(c.attributes ?? []).some((a) => a.id === c.tie_break)) err(`tie_break "${c.tie_break}" is not an attribute`);
    if (!Array.isArray(c.features) || !c.features.length) err('needs features');
    const seen = new Set();
    for (const f of c.features ?? []) {
      if (!f?.id || !f?.question || !Array.isArray(f?.values) || f.values.length < 2) err(`feature ${JSON.stringify(f?.id)} needs id, question and at least two values`);
      if (seen.has(f?.id)) err(`feature "${f.id}" is defined twice`);
      seen.add(f?.id);
      for (const v of f?.values ?? []) {
        if (!v?.id || !v?.label || !v?.meaning) err(`feature "${f.id}": every value needs id, label and meaning`);
        if (v?.id === 'unknown') err(`feature "${f.id}": "unknown" is implicit; do not list it`);
      }
      if (f?.only_with !== undefined && !isIdList(f.only_with)) err(`feature "${f.id}": only_with must be a list of distinct method ids`);
    }
    // Guide text that belongs to particular methods: <!-- only_with: id, id -->...<!-- /only_with -->.
    // The site leaves it out when none of those methods is in the build (for example a draft).
    if (typeof c.guide === 'string') {
      const rest = c.guide.replace(ONLY_WITH_BLOCK, (_, ids) => {
        if (!isIdList(ids.split(',').map((s) => s.trim()))) err(`guide: only_with block lists "${ids}"; give distinct method ids`);
        return '';
      });
      if (/only_with/.test(rest)) err('guide: only_with markers must come in pairs, <!-- only_with: id --> ... <!-- /only_with -->, without nesting');
    }
    if (!Array.isArray(c.not_covered) || c.not_covered.some((n) => typeof n?.problem !== 'string' || typeof n?.instead !== 'string')) err('needs a not_covered list of { problem, instead }');
    // Feature-value sets used by incompatible and not_covered[].when.
    const checkSet = (set, where) => {
      if (!set || typeof set !== 'object' || !Object.keys(set).length) { err(`${where}: needs at least one feature`); return; }
      for (const [fid, values] of Object.entries(set)) {
        const f = (c.features ?? []).find((x) => x.id === fid);
        if (!f) err(`${where}: unknown feature "${fid}"`);
        else if (!Array.isArray(values) || !values.length || values.some((v) => !f.values.some((x) => x.id === v))) err(`${where}: "${fid}" needs a list of its values`);
      }
    };
    (c.incompatible ?? []).forEach((set, i) => checkSet(set, `incompatible[${i}]`));
    (c.not_covered ?? []).forEach((n, i) => {
      (n.when ?? []).forEach((set, j) => checkSet(set, `not_covered[${i}].when[${j}]`));
      if (n.exclusive !== undefined && typeof n.exclusive !== 'boolean') err(`not_covered[${i}].exclusive must be true or false`);
      if (n.exclusive && !(n.when ?? []).length) err(`not_covered[${i}]: exclusive needs when conditions`);
    });
    if (c.default_order !== undefined && (!Array.isArray(c.default_order) || new Set(c.default_order).size !== c.default_order.length)) err('default_order must be a list of distinct method ids');
    categories[id] = c;
  }
  return { categories, errors };
}
const NAME_RE = /^[a-z0-9]+(-[a-z0-9]+)*$/;
const REQUIRED_HEADINGS = [/^##\s+(\d+\.\s+)?when to use\b/im, /^##\s+(\d+\.\s+)?when not to use\b/im];

// Index entries point to an external project. Everything they say about it must come from
// a source, so the sections below may hold only bulleted statements, each with a link to
// one of the entry's sources or into the project's repository at the reviewed commit, plus
// italic notes (_..._). They must carry the index notice and contain no code blocks: how to
// install and run the project is left to its own guides.
const INDEX_SOURCED_SECTIONS = ['what it does', 'when to use', 'when not to use', 'key cautions'];
const INDEX_HEADINGS = [/^##\s+(\d+\.\s+)?key cautions\b/im, /^##\s+(\d+\.\s+)?official guides\b/im];

/** Body of the `## <title>` section (up to the next `## `), or null. */
function section(body, title) {
  const re = new RegExp(`^##\\s+(?:\\d+\\.\\s+)?${title.replace(/ /g, '\\s+')}\\b[^\\n]*\\n([\\s\\S]*?)(?=^##\\s|(?![\\s\\S]))`, 'im');
  const m = re.exec(body);
  return m ? m[1] : null;
}

/** Problems with an index entry's meta.yaml upstream block and SKILL.md body. */
export function indexEntryErrors(meta, body) {
  const errors = [];
  const up = meta.upstream;
  if (!up?.repository || !up?.reviewed?.commit) return ['index entry needs upstream.repository and upstream.reviewed.commit'];
  if (meta.evidence || meta.runtime) errors.push('index entry must not have evidence or runtime: fhat does not run or verify external projects');
  const pinned = [`${up.repository}/blob/${up.reviewed.commit}/`, `${up.repository}/tree/${up.reviewed.commit}`];
  const isPinned = (url) => pinned.some((p) => url.startsWith(p));
  const intoRepo = (url) => url === up.repository || url.startsWith(`${up.repository}/`);
  for (const [i, g] of (up.guides ?? []).entries()) {
    if (!isPinned(g.url)) errors.push(`upstream.guides[${i}] must link to ${up.repository}/blob/${up.reviewed.commit}/...`);
  }
  const sourceUrls = [];
  for (const [i, src] of (meta.sources ?? []).entries()) {
    if (src.url) {
      if (intoRepo(src.url) && !isPinned(src.url)) errors.push(`sources[${i}] links into the repository without the reviewed commit`);
      sourceUrls.push(src.url);
    }
    if (src.doi) sourceUrls.push(`https://doi.org/${src.doi}`);
    if (src.arxiv) sourceUrls.push(`https://arxiv.org/abs/${src.arxiv}`);
  }
  const allowed = (url) => isPinned(url) || sourceUrls.some((u) => url === u || url.startsWith(`${u}#`));

  if (!/^>\s*\*\*Index entry\.\*\*/m.test(body)) errors.push('SKILL.md must start its text with the notice "> **Index entry.** ..."');
  if (!/contact@fhat\.dev/.test(body)) errors.push('SKILL.md notice must say where authors can request corrections (contact@fhat.dev)');
  if (/^\s*(```|~~~)/m.test(body)) errors.push('SKILL.md of an index entry must not contain code blocks; leave commands to the project\'s guides');
  for (const re of INDEX_HEADINGS) if (!re.test(body)) errors.push(`SKILL.md is missing a section matching ${re}`);

  const links = (text) => [...text.matchAll(/\]\((https?:\/\/[^)\s]+)\)/g)].map((m) => m[1]);
  for (const url of links(body)) if (intoRepo(url) && !isPinned(url)) errors.push(`SKILL.md links into the repository without the reviewed commit: ${url}`);

  for (const title of INDEX_SOURCED_SECTIONS) {
    const text = section(body, title);
    if (text === null) { if (title !== 'what it does') errors.push(`SKILL.md has no "${title}" section`); continue; }
    const items = [];
    for (const line of text.split('\n')) {
      if (!line.trim()) continue;
      if (/^[-*]\s+/.test(line)) items.push(line);
      else if (/^\s{2,}\S/.test(line) && items.length) items[items.length - 1] += ` ${line.trim()}`;
      else if (!/^_.*_\s*$/.test(line.trim())) errors.push(`SKILL.md "${title}": only bulleted statements with sources and italic notes are allowed, found: ${line.trim().slice(0, 60)}`);
    }
    for (const item of items) {
      const urls = links(item);
      if (!urls.length) errors.push(`SKILL.md "${title}": statement without a source link: ${item.replace(/^[-*]\s+/, '').slice(0, 60)}`);
      for (const url of urls) if (!allowed(url)) errors.push(`SKILL.md "${title}": ${url} is neither a source of this entry nor a pinned link into its repository`);
    }
  }
  const guides = section(body, 'official guides') ?? '';
  for (const g of up.guides ?? []) if (!guides.includes(g.url)) errors.push(`SKILL.md "Official guides" does not link ${g.title} (${g.url})`);
  return errors;
}

export function checkMethods(root = ROOT) {
  const schema = JSON.parse(readFileSync(join(ROOT, 'schema/meta.schema.json'), 'utf8'));
  const validate = new Ajv2020({ allErrors: true, strict: true, strictRequired: false, allowUnionTypes: true }).compile(schema);
  const { categories, errors } = loadCategories(root);
  const methods = methodDirs(root);
  const ids = new Set(methods.map((m) => m.id));
  const loaded = [];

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

    // Categories: attributes, applicability and examples per category.
    const cats = meta.categories ?? [];
    for (const cat of cats) {
      const c = categories[cat];
      if (!c) { err(`unknown category "${cat}" (no categories/${cat}.yaml)`); continue; }
      for (const e of attributeErrors(c, meta.attributes?.[cat])) err(`attributes.${cat}: ${e}`);
      if (!meta.applicability?.[cat]) err(`applicability has no entry for "${cat}"`);
      else { try { checkApplicability(c, meta.applicability[cat], `applicability.${cat}`); } catch (e) { err(e.message); } }
      if (!(meta.examples ?? []).some((x) => x.category === cat && x.fits)) err(`needs at least one example that fits in "${cat}"`);
    }
    for (const key of Object.keys(meta.attributes ?? {})) if (!cats.includes(key)) err(`attributes has "${key}", which is not in categories`);
    for (const key of Object.keys(meta.applicability ?? {})) if (!cats.includes(key)) err(`applicability has "${key}", which is not in categories`);
    for (const [i, x] of (meta.examples ?? []).entries()) {
      if (!cats.includes(x.category)) { err(`examples[${i}]: category "${x.category}" is not in categories`); continue; }
      if (categories[x.category]) { try { checkFeatures(categories[x.category], x.features); } catch (e) { err(`examples[${i}]: ${e.message}`); } }
      if (x.use_instead && !ids.has(x.use_instead)) err(`examples[${i}]: use_instead "${x.use_instead}" is not a method`);
      if (x.fits && x.use_instead) err(`examples[${i}]: use_instead only makes sense with fits: false`);
    }

    let front;
    try { front = parseFrontMatter(readFileSync(skillPath, 'utf8')); } catch (e) { err(`SKILL.md front matter is not valid YAML: ${e.message}`); continue; }
    const { data, body } = front;
    if (!data) { err('SKILL.md has no front matter'); continue; }
    if (data.name !== id) err(`SKILL.md name "${data.name}" does not match folder name`);
    if (typeof data.name !== 'string' || !NAME_RE.test(data.name) || data.name.length > 64) err('SKILL.md name must be lowercase-hyphen, at most 64 characters');
    if (typeof data.description !== 'string' || !data.description.trim()) err('SKILL.md description is empty');
    else if (data.description.length > 1024) err(`SKILL.md description is ${data.description.length} characters; at most 1024`);
    for (const re of REQUIRED_HEADINGS) if (!re.test(body)) err(`SKILL.md is missing a section matching ${re}`);
    if (meta.level === 'index') for (const e of indexEntryErrors(meta, body)) err(e);

    for (const ref of [...(meta.related ?? []), ...(meta.supersedes ? [meta.supersedes] : [])]) {
      if (ref === id) err('a method cannot reference itself');
      else if (!ids.has(ref)) err(`references unknown method "${ref}"`);
    }
    // Sources: each needs a role, a short author citation and a year. A method should have an
    // origin source; without one, its short citation falls back to its references (allowed, silent).
    for (const [i, s] of (meta.sources ?? []).entries()) {
      if (s?.role !== 'origin' && s?.role !== 'reference') err(`sources[${i}] needs role: origin or reference`);
      if (typeof s?.short !== 'string' || !s.short.trim()) err(`sources[${i}] needs short (the author part of a short citation)`);
      if (!Number.isInteger(s?.year)) err(`sources[${i}] needs year (an integer)`);
    }
    // Implementations in well-known libraries: at most 4, https documentation links, a note for variants.
    const impls = meta.implementations ?? [];
    if (impls.length > 4) err(`implementations lists ${impls.length} libraries; at most 4`);
    for (const [i, x] of impls.entries()) {
      let url;
      try { url = new URL(x?.url); } catch { url = null; }
      if (!url || url.protocol !== 'https:') err(`implementations[${i}] url must be an https link to the library's documentation`);
      if (x?.match === 'variant' && !(typeof x.note === 'string' && x.note.trim())) err(`implementations[${i}] has match: variant and needs a note explaining the difference`);
    }

    loaded.push({ ...meta, name: (/^#\s+(.+)$/m.exec(body) ?? [])[1]?.trim() ?? id });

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
      err(`${meta.level} entry has code folders; set level: full or remove them`);
    }
  }
  for (const [cid, c] of Object.entries(categories)) {
    for (const mid of c.default_order ?? []) {
      const m = loaded.find((x) => x.id === mid);
      if (!m) errors.push(`categories/${cid}.yaml: default_order lists unknown method "${mid}"`);
      else if (!(m.categories ?? []).includes(cid)) errors.push(`categories/${cid}.yaml: default_order lists "${mid}", which is not in this category`);
    }
    // only_with: the listed methods must exist here, and a feature that can disappear from
    // a build may only be used by those methods and not by the category's own rules.
    const inCategory = (mid) => loaded.some((x) => x.id === mid && (x.categories ?? []).includes(cid));
    const guideIds = [...c.guide.matchAll(ONLY_WITH_BLOCK)].flatMap((b) => b[1].split(',').map((s) => s.trim()));
    for (const mid of guideIds) if (!inCategory(mid)) errors.push(`categories/${cid}.yaml: guide only_with lists "${mid}", which is not a method in this category`);
    for (const f of (c.features ?? []).filter((x) => Array.isArray(x.only_with))) {
      for (const mid of f.only_with) if (!inCategory(mid)) errors.push(`categories/${cid}.yaml: feature "${f.id}" only_with lists "${mid}", which is not a method in this category`);
      const sets = [...(c.incompatible ?? []), ...(c.not_covered ?? []).flatMap((n) => n.when ?? [])];
      if (sets.some((s) => f.id in s)) errors.push(`categories/${cid}.yaml: feature "${f.id}" has only_with, so incompatible and not_covered must not use it`);
      for (const m of loaded.filter((x) => !f.only_with.includes(x.id))) {
        const a = m.applicability?.[cid] ?? {};
        const uses = ['requires', 'excludes', 'good_for'].some((k) => a[k] && f.id in a[k])
          || (a.excludes_when ?? []).some((s) => f.id in s)
          || (m.examples ?? []).some((x) => x.category === cid && x.features && f.id in x.features);
        if (uses) errors.push(`${m.id}: uses feature "${f.id}", which is only_with ${f.only_with.join(', ')}`);
      }
    }
  }

  // Selection tests: every example, run through the same rules the MCP server uses.
  for (const m of loaded) {
    for (const [i, x] of (m.examples ?? []).entries()) {
      const c = categories[x.category];
      if (!c) continue;
      let r;
      try { r = selectMethods(c, loaded, x.features); } catch (e) { errors.push(`${m.id}: examples[${i}]: ${e.message}`); continue; }
      const ranked = [...r.candidates, ...r.others];
      const pos = ranked.findIndex((cand) => cand.id === m.id);
      const order = ranked.map((cand) => cand.id).join(', ') || 'none';
      if (x.fits && (pos < 0 || pos > 2)) {
        const ex = r.excluded.find((e) => e.id === m.id);
        const why = (b) => (b.feature ? `${b.rule} ${b.feature}=${b.value}` : `${b.rule} ${Object.entries(b.features ?? {}).map(([k, v]) => `${k}=${v}`).join(' and ')}`);
        errors.push(`${m.id}: examples[${i}] should fit, but ${ex ? `it is excluded (${ex.because.map(why).join('; ')})` : `it ranks ${pos + 1}`}; ranking: ${order}`);
      }
      if (!x.fits && pos >= 0) {
        const other = x.use_instead ? ranked.findIndex((cand) => cand.id === x.use_instead) : -1;
        if (!x.use_instead || other < 0 || other > pos) errors.push(`${m.id}: examples[${i}] should not fit, but it is a candidate at rank ${pos + 1}${x.use_instead ? ` above or without ${x.use_instead}` : ''}; ranking: ${order}`);
      }
    }
  }
  return { errors, count: methods.length };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { errors, count } = checkMethods(process.argv[2] ?? ROOT);
  report(`check (${count} methods)`, errors);
}
