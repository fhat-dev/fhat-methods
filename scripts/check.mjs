// Validate the category files and every method: meta.yaml against the schema and
// its categories' attribute definitions and problem forms, SKILL.md front matter and
// required sections, cross references, the files a full skill must have, and the
// method's examples run through the selection rules in lib/select.mjs, and each category's
// coverage (scripts/coverage.mjs): help on every question and no unexplained empty result.
// Reproduction records are checked too: every run's mean must lie in its accept range, and each
// record's status is derived from the current code_hash (lib/reproductions.mjs). A maintainer's run
// must be by someone listed in MAINTAINERS.yaml, and SKILL.md must say when a result has not yet
// been reproduced.
// Usage: node scripts/check.mjs [root]
import { readFileSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';
import { readdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import Ajv2020 from 'ajv/dist/2020.js';
import { ROOT, methodDirs, parseFrontMatter, readYaml, listFiles, report } from './lib.mjs';
import { selectMethods, checkFeatures, checkApplicability } from '../lib/select.mjs';
import { attributeErrors } from '../lib/attributes.mjs';
import { categoryCoverage } from './coverage.mjs';
import { codeHash } from './code-hash.mjs';
import { reproductionErrors, reproductionStatus } from '../lib/reproductions.mjs';

const SCHEMA_VERSION = 3;
const CATEGORY_FORMAT = 2;
const ATTRIBUTE_TYPES = ['boolean', 'order', 'count', 'enum', 'list', 'text'];
const MIGRATE = 'node scripts/migrate/2-to-3.mjs';
// schema_version 3 and category format 2 removed drafts from main: no status: draft, and no
// only_with on questions or guide passages. A method that is not ready lives on its own branch,
// together with any question or guide text that belongs to it.
const DRAFTS_ON_BRANCHES = 'drafts live on their own branches, not on main; put the method and any question or guide text that belongs to it on the method\'s branch';
const ONLY_WITH_MARKER = /<!--\s*\/?\s*only_with\b/;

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
    if (c?.format !== CATEGORY_FORMAT) { err(`format is ${c?.format}, expected ${CATEGORY_FORMAT}; run ${MIGRATE}`); continue; }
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
      if (f?.only_with !== undefined) err(`feature "${f.id}": only_with was removed in format ${CATEGORY_FORMAT}: ${DRAFTS_ON_BRANCHES}`);
    }
    if (typeof c.guide === 'string' && ONLY_WITH_MARKER.test(c.guide)) err(`guide: <!-- only_with --> passages were removed in format ${CATEGORY_FORMAT}: ${DRAFTS_ON_BRANCHES}`);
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
      for (const k of ['only_with', 'unless_with']) if (n?.[k] !== undefined) err(`not_covered[${i}]: ${k} is not part of format ${CATEGORY_FORMAT}: ${DRAFTS_ON_BRANCHES}`);
    });
    if (c.optional_methods !== undefined) err(`optional_methods is not part of format ${CATEGORY_FORMAT}: ${DRAFTS_ON_BRANCHES}`);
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

// Maths is written as LaTeX in $...$ or $$...$$; the site renders it to MathML with KaTeX.
// Unicode maths outside code and outside $...$ (for example ‖V − WH‖²_F or Wᵀ) shows as plain
// text and is ambiguous for agents. \left...\right and \big... are not stretched reliably in
// MathML; name tall subexpressions instead.
const UNICODE_MATH = /[²³⁻¹ᵀ⊙‖≈∑Σ√∂∇₀₁₂₃₄₅₆₇₈₉ᵢⱼₖₙ]/u;
export function mathWarnings(body) {
  const out = [];
  const noCode = body.replace(/^(```|~~~)[\s\S]*?^\1/gm, '').replace(/`[^`\n]*`/g, '');
  const tex = [...noCode.matchAll(/\$\$([\s\S]+?)\$\$|\$(?!\s)((?:\\\$|[^$\n])+?)(?<!\s)\$/g)].map((m) => m[1] ?? m[2]);
  const prose = noCode.replace(/\$\$[\s\S]+?\$\$|\$(?!\s)(?:\\\$|[^$\n])+?(?<!\s)\$/g, '');
  const lines = prose.split('\n').filter((l) => UNICODE_MATH.test(l));
  if (lines.length) out.push(`has Unicode maths outside $...$ on ${lines.length} line(s), e.g. "${lines[0].trim().slice(0, 60)}"; write formulas as LaTeX in $...$ or $$...$$`);
  if (tex.some((t) => /\\(left|right|big|Big|bigg|Bigg)\b/.test(t))) out.push('uses \\left...\\right or \\big... in maths; browsers do not stretch these reliably in MathML, so name tall subexpressions instead');
  return out;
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

const LOGIN_RE = /^[A-Za-z0-9](?:-?[A-Za-z0-9])*$/;
// SKILL.md says this while a reproduction is planned or reported (CONTRIBUTING.md, Reproductions).
const NOT_REPRODUCED = 'not yet been reproduced';
const NOT_REPRODUCED_RE = /not\s+yet\s+been\s+reproduced/i;

/** The GitHub logins in MAINTAINERS.yaml, lowercased, and problems with the file's shape. */
export function loadMaintainers(root = ROOT) {
  const path = join(root, 'MAINTAINERS.yaml');
  const errors = [];
  const logins = new Set();
  if (!existsSync(path)) return { logins, errors, missing: true };
  const err = (msg) => errors.push(`MAINTAINERS.yaml: ${msg}`);
  let data;
  try { data = readYaml(path); } catch (e) { err(`not valid YAML: ${e.message}`); return { logins, errors }; }
  if (!data || typeof data !== 'object' || Array.isArray(data)) { err('must be a mapping with a "maintainers" list'); return { logins, errors }; }
  for (const key of Object.keys(data)) if (key !== 'maintainers') err(`unknown key "${key}"; only "maintainers" is allowed`);
  if (!Array.isArray(data.maintainers) || !data.maintainers.length) { err('"maintainers" must be a non-empty list'); return { logins, errors }; }
  for (const [i, m] of data.maintainers.entries()) {
    if (!m || typeof m !== 'object' || Array.isArray(m)) { err(`maintainers[${i}] must be {github: <login>}`); continue; }
    for (const key of Object.keys(m)) if (key !== 'github') err(`maintainers[${i}]: unknown key "${key}"; only "github" is allowed`);
    if (typeof m.github !== 'string' || !LOGIN_RE.test(m.github) || m.github.length > 39) { err(`maintainers[${i}]: github "${m.github}" is not a GitHub login`); continue; }
    const login = m.github.toLowerCase();
    if (logins.has(login)) err(`maintainers[${i}]: "${m.github}" is listed twice`);
    logins.add(login);
  }
  return { logins, errors };
}

export function checkMethods(root = ROOT, { coverage = true } = {}) {
  const schema = JSON.parse(readFileSync(join(ROOT, 'schema/meta.schema.json'), 'utf8'));
  const validate = new Ajv2020({ allErrors: true, strict: true, strictRequired: false, allowUnionTypes: true }).compile(schema);
  const { categories, errors } = loadCategories(root);
  const maintainers = loadMaintainers(root);
  errors.push(...maintainers.errors);
  const methods = methodDirs(root);
  const ids = new Set(methods.map((m) => m.id));
  const loaded = [];
  const bodies = [];
  const reproductions = [];
  const warnings = [];

  for (const { id, dir } of methods) {
    const err = (msg) => errors.push(`${id}: ${msg}`);
    const metaPath = join(dir, 'meta.yaml');
    const skillPath = join(dir, 'SKILL.md');
    if (!existsSync(metaPath)) { err('missing meta.yaml'); continue; }
    if (!existsSync(skillPath)) { err('missing SKILL.md'); continue; }

    let meta;
    try { meta = readYaml(metaPath); } catch (e) { err(`meta.yaml is not valid YAML: ${e.message}`); continue; }
    if (meta?.schema_version !== SCHEMA_VERSION) {
      err(`schema_version is ${meta?.schema_version}, expected ${SCHEMA_VERSION}; run ${MIGRATE}`);
      continue;
    }
    if (meta.status === 'draft') err(`status: draft was removed in schema_version ${SCHEMA_VERSION}: ${DRAFTS_ON_BRANCHES}; use status: published`);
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
    bodies.push({ id, body });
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
      // Reproductions (tier 2): CI does not run them, but checks the record and derives its status.
      const reps = meta.reproductions ?? [];
      const seenIds = new Set();
      for (const [i, r] of reps.entries()) {
        const where = `reproductions[${i}] "${r?.id}"`;
        if (seenIds.has(r?.id)) err(`${where}: id is used twice`);
        seenIds.add(r?.id);
        for (const e of reproductionErrors(r)) err(`${where}: ${e}`);
        for (const [j, run] of (r?.runs ?? []).entries()) {
          if (run?.role !== 'maintainer' || typeof run.by !== 'string') continue;
          if (!maintainers.logins.has(run.by.toLowerCase())) err(`${where}: runs[${j}] has role: maintainer, but "${run.by}" is not listed in MAINTAINERS.yaml${maintainers.missing ? ' (there is no MAINTAINERS.yaml)' : ''}; use role: contributor`);
        }
        if (typeof r?.script !== 'string') continue;
        let hash = null;
        try { hash = codeHash(dir, r.script); } catch (e) { err(`${where}: ${e.message}`); continue; }
        const status = reproductionStatus(r, hash);
        if (status === 'stale') warnings.push(`${id}: ${where} is stale: no run matches the current code_hash ${hash}; run it again, and until then say in SKILL.md that the result has ${NOT_REPRODUCED} for the current code`);
        if ((status === 'planned' || status === 'reported') && !NOT_REPRODUCED_RE.test(body)) {
          err(`${where} is ${status}: SKILL.md must say that its result has "${NOT_REPRODUCED}" here, for example: "The published value of ${r.published} (${r.cites}) has ${NOT_REPRODUCED} here."`);
        }
        reproductions.push({ method: id, id: r.id, status, code_hash: hash });
      }
      const statuses = reproductions.filter((x) => x.method === id).map((x) => x.status);
      if (statuses.length && statuses.every((s) => s === 'verified') && NOT_REPRODUCED_RE.test(body)) {
        warnings.push(`${id}: SKILL.md says a result has "${NOT_REPRODUCED}", but every reproduction is verified; remove the outdated sentence`);
      }
      for (const f of files.filter((f) => f.startsWith('reproduce/'))) {
        const script = f.replace(/\.lock$/, '');
        if (!reps.some((r) => r?.script === script)) err(`${f} does not belong to a script listed under reproductions`);
      }
    } else if (files.some((f) => /^(reference|examples|verify|checks|reproduce)\//.test(f))) {
      err(`${meta.level} entry has code folders; set level: full or remove them`);
    }
  }
  for (const [cid, c] of Object.entries(categories)) {
    for (const mid of c.default_order ?? []) {
      const m = loaded.find((x) => x.id === mid);
      if (!m) errors.push(`categories/${cid}.yaml: default_order lists unknown method "${mid}"`);
      else if (!(m.categories ?? []).includes(cid)) errors.push(`categories/${cid}.yaml: default_order lists "${mid}", which is not in this category`);
    }
  }

  // Category coverage: help on every question, and every fully answered form either gives a
  // method or is explained by a not_covered entry.
  for (const [cid, c] of coverage ? Object.entries(categories) : []) {
    const cov = categoryCoverage(c, loaded);
    for (const e of cov.errors) errors.push(`categories/${cid}.yaml: ${e}`);
    for (const w of cov.warnings) warnings.push(`categories/${cid}.yaml: ${w}`);
  }

  for (const { id, body } of bodies) for (const w of mathWarnings(body)) warnings.push(`${id}: SKILL.md ${w}`);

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
  return { errors, warnings, count: methods.length, reproductions };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { errors, warnings, count, reproductions } = checkMethods(process.argv[2] ?? ROOT);
  for (const r of reproductions) console.log(`reproduction ${r.method}/${r.id}: ${r.status}`);
  report(`check (${count} methods)`, errors, warnings);
}
