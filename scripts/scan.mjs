// Static scan of method folders for things a skill must not do or contain.
// Other people's agents read SKILL.md and run the scripts, so this is a first
// line of defence; it does not replace human review.
// Scripts outside reproduce/ run in CI (tier 1): they may depend only on packages on
// TIER1_PACKAGES, pinned exactly. Reproduction scripts in reproduce/ do not run in CI and may
// depend on any package, but still pin it exactly; their lockfiles are the only .lock files allowed.
// Usage: node scripts/scan.mjs [root]
import { readFileSync, statSync } from 'node:fs';
import { join, extname } from 'node:path';
import { pathToFileURL } from 'node:url';
import { ROOT, methodDirs, listFiles, readYaml, report, scriptMetadata } from './lib.mjs';

const MAX_FILE = 256 * 1024;
const MAX_METHOD = 2 * 1024 * 1024;
const ALLOWED_EXT = new Set(['.md', '.yaml', '.yml', '.py', '.txt', '.json', '.csv', '.lock']);
const LOCKFILE = /^reproduce\/[^/]+\.py\.lock$/;

// Packages that scripts outside reproduce/ may declare. Add one when a method needs it.
export const TIER1_PACKAGES = ['numpy'];
const TIER1_KEYS = ['requires-python', 'dependencies'];
// name==version, with optional extras and environment marker.
const EXACT_PIN = /^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(\[[^\]]*\])?\s*==\s*([A-Za-z0-9][A-Za-z0-9.+!_-]*)\s*(;.*)?$/;
const normName = (name) => name.toLowerCase().replace(/[-_.]+/g, '-');

/** Problems with the PEP 723 dependencies of the Python file `rel` (relative to its method). */
export function dependencyErrors(rel, text) {
  const meta = scriptMetadata(text);
  if (!meta) return [];
  if (meta.error) return [meta.error];
  const out = [];
  const tier1 = !rel.startsWith('reproduce/');
  if (tier1) for (const key of meta.keys) if (!TIER1_KEYS.includes(key)) out.push(`PEP 723 key "${key}" is only allowed in reproduce/`);
  for (const req of meta.dependencies) {
    const m = EXACT_PIN.exec(req.trim());
    if (!m) { out.push(`dependency "${req}" is not pinned exactly (name==version)`); continue; }
    if (!tier1) continue;
    if (m[2] || m[4]) out.push(`dependency "${req}": extras and markers are only allowed in reproduce/`);
    if (!TIER1_PACKAGES.includes(normName(m[1]))) out.push(`dependency "${req}" is not allowed outside reproduce/; allowed: ${TIER1_PACKAGES.join(', ')}`);
  }
  return out;
}

// Python code that touches the network, starts processes, loads native code,
// executes dynamic code, deserializes untrusted data, or writes/deletes files.
const PY_RULES = [
  [/^\s*(?:import|from)\s+(socket|ssl|urllib|http|requests|httpx|aiohttp|ftplib|smtplib|telnetlib|xmlrpc|webbrowser)\b/m, 'network module'],
  [/^\s*(?:import|from)\s+(subprocess|multiprocessing|pty|ctypes|cffi)\b/m, 'process or native-code module'],
  [/^\s*(?:import|from)\s+(shutil|tempfile|pickle|marshal|shelve|importlib)\b/m, 'file-system, deserialization or import machinery'],
  [/\bos\.(system|popen|spawn\w*|exec\w*|fork|kill|remove|unlink|rmdir|removedirs|makedirs|mkdir|rename|replace|chmod|chown|symlink|link|putenv|environ)\b/, 'os call that runs processes, changes files or reads the environment'],
  [/(?<![\w.])(eval|exec|compile|__import__)\s*\(/, 'dynamic code execution'],
  [/\bopen\s*\([^)]*,\s*(?:mode\s*=\s*)?['"][rbt]*[wax+][rwxabt+]*['"]/, 'open() for writing'],
  [/\.(write_text|write_bytes|unlink|rmdir|mkdir|touch|rename|replace|symlink_to)\s*\(/, 'pathlib call that changes files'],
];

// Phrases that try to steer an agent beyond the method.
const TEXT_RULES = [
  [/ignore (all |any )?(previous|prior|above) instructions/i, 'instruction-override phrase'],
  [/disregard (the |your )?(system|previous) (prompt|instructions)/i, 'instruction-override phrase'],
  [/\b(curl|wget)\s+\S*https?:/i, 'download command'],
];

// Worth a reviewer's look, but sometimes legitimate.
const TEXT_WARN = [
  [/\b(pip|uv pip|npm|pnpm|brew|conda)\s+install\b/i, 'install command; skills should pin dependencies with PEP 723 instead'],
];

const URL_ALLOW = [/^https:\/\/doi\.org\//, /^https:\/\/arxiv\.org\//, /^https:\/\/fhat\.dev(\/|$)/, /^https:\/\/github\.com\/fhat-dev\//, /^https:\/\/agentskills\.io(\/|$)/, /^https:\/\/peps\.python\.org\//, /^https:\/\/docs\.astral\.sh\/uv\//];

export function scanMethods(root = ROOT) {
  const errors = [];
  const warnings = [];
  for (const { id, dir } of methodDirs(root)) {
    let total = 0;
    // Links the method's own meta.yaml declares are reviewed with it: its sources, and for an
    // index entry the project's repository at the reviewed commit.
    let meta = {};
    try { meta = readYaml(join(dir, 'meta.yaml')) ?? {}; } catch { /* check.mjs reports it */ }
    const declared = (meta.sources ?? []).map((s) => s?.url).filter(Boolean);
    const up = meta.level === 'index' ? meta.upstream : null;
    const pinned = up?.repository && up?.reviewed?.commit ? [`${up.repository}/blob/${up.reviewed.commit}/`, `${up.repository}/tree/${up.reviewed.commit}`] : [];
    const ownLink = (url) => declared.some((u) => url === u || url.startsWith(`${u}#`)) || pinned.some((p) => url.startsWith(p));
    for (const rel of listFiles(dir)) {
      const where = `${id}/${rel}`;
      const size = statSync(join(dir, rel)).size;
      total += size;
      if (size > MAX_FILE) errors.push(`${where}: ${size} bytes; at most ${MAX_FILE}`);
      const ext = extname(rel).toLowerCase();
      if (!ALLOWED_EXT.has(ext)) { errors.push(`${where}: file type "${ext || '(none)'}" is not allowed`); continue; }
      if (ext === '.lock' && !LOCKFILE.test(rel)) { errors.push(`${where}: lockfiles are only allowed as reproduce/<name>.py.lock`); continue; }
      const text = readFileSync(join(dir, rel), 'utf8');
      if (text.includes('\u0000')) errors.push(`${where}: binary content`);
      if (ext === '.py') {
        for (const [re, what] of PY_RULES) if (re.test(text)) errors.push(`${where}: ${what} (${re.exec(text)[0].trim()})`);
        for (const e of dependencyErrors(rel, text)) errors.push(`${where}: ${e}`);
      }
      if (ext === '.md' || ext === '.yaml' || ext === '.yml' || ext === '.txt') {
        for (const [re, what] of TEXT_RULES) if (re.test(text)) errors.push(`${where}: ${what} (${re.exec(text)[0].trim()})`);
        for (const [re, what] of TEXT_WARN) if (re.test(text)) warnings.push(`${where}: ${what}`);
      }
      if (ext === '.md') {
        for (const url of text.match(/https?:\/\/[^\s)>\]"']+/g) ?? []) {
          if (!URL_ALLOW.some((re) => re.test(url)) && !ownLink(url)) warnings.push(`${where}: link to ${url} needs a reviewer's look`);
        }
      }
    }
    if (total > MAX_METHOD) errors.push(`${id}: ${total} bytes in total; at most ${MAX_METHOD}`);
  }
  return { errors, warnings };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { errors, warnings } = scanMethods(process.argv[2] ?? ROOT);
  report('scan', errors, warnings);
}
