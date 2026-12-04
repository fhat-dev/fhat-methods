// Download the pinned dependencies of the examples, verification, checks and reference
// scripts into the uv cache, so that `npm run verify` can run them with `uv run --offline`.
// Wheels only (--no-build): no package build script runs. Scripts in reproduce/ are skipped,
// as are scripts whose dependencies the scan rejects. Needs the network.
// Usage: node scripts/prefetch.mjs [method-id ...]
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { ROOT, methodDirs, listFiles, readYaml, report, scriptMetadata } from './lib.mjs';
import { dependencyErrors } from './scan.mjs';

const TIER1 = /^(examples|verify|checks|reference)\/.+\.py$/;

/**
 * The tier-1 scripts that declare dependencies, one per distinct PEP 723 block:
 * { scripts: [{ id, dir, script, dependencies }], errors }.
 */
export function prefetchList(root = ROOT, only = new Set()) {
  const scripts = [];
  const errors = [];
  const seen = new Set();
  for (const { id, dir } of methodDirs(root)) {
    if (only.size && !only.has(id)) continue;
    let meta;
    try { meta = readYaml(join(dir, 'meta.yaml')); } catch { continue; /* check.mjs reports it */ }
    if (meta?.level !== 'full') continue;
    for (const script of listFiles(dir).filter((f) => TIER1.test(f))) {
      const text = readFileSync(join(dir, script), 'utf8');
      const block = scriptMetadata(text);
      if (!block?.dependencies?.length) continue;
      const bad = dependencyErrors(script, text);
      if (bad.length) { errors.push(...bad.map((e) => `${id}/${script}: ${e}; not fetched`)); continue; }
      const key = /^# \/\/\/ script[\s\S]*?^# \/\/\/$/m.exec(text)[0];
      if (seen.has(key)) continue;
      seen.add(key);
      scripts.push({ id, dir, script, dependencies: block.dependencies });
    }
  }
  return { scripts, errors };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { scripts, errors } = prefetchList(ROOT, new Set(process.argv.slice(2)));
  if (scripts.length) {
    const uv = spawnSync('uv', ['--version'], { encoding: 'utf8' });
    if (uv.error || uv.status !== 0) {
      console.log('error: uv is required (https://docs.astral.sh/uv/)');
      process.exit(1);
    }
  }
  for (const { id, dir, script, dependencies } of scripts) {
    // The same interpreter discovery as verify-methods.mjs, so the cached wheels match.
    const res = spawnSync('uv', ['sync', '--script', script, '--no-build', '--no-python-downloads', '--quiet'], {
      cwd: dir,
      encoding: 'utf8',
      timeout: 600_000,
    });
    const tag = `${id}/${script}`;
    if (res.error) errors.push(`${tag}: ${res.error.message}`);
    else if (res.status !== 0) errors.push(`${tag}: exit status ${res.status}\n${res.stdout}${res.stderr}`);
    else console.log(`ok   ${tag} (${dependencies.join(', ')})`);
  }
  report(`prefetch (${scripts.length} dependency sets)`, errors);
}
