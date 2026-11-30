// Run the examples and verification scripts of every full skill, offline.
// Each examples/<name>.py must print exactly examples/<name>.expected.txt;
// each verify/<name>.py must exit with status 0.
// Usage: node scripts/verify-methods.mjs [method-id ...]
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { ROOT, methodDirs, listFiles, readYaml, report } from './lib.mjs';

const only = new Set(process.argv.slice(2));
const errors = [];
let ran = 0;

const uv = spawnSync('uv', ['--version'], { encoding: 'utf8' });
if (uv.error || uv.status !== 0) {
  console.log('error: uv is required (https://docs.astral.sh/uv/)');
  process.exit(1);
}

function run(dir, script) {
  const started = Date.now();
  const res = spawnSync('uv', ['run', '--offline', '--no-python-downloads', '--no-project', '--quiet', script], {
    cwd: dir,
    encoding: 'utf8',
    timeout: 300_000,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', PYTHONHASHSEED: '0' },
  });
  return { ...res, seconds: (Date.now() - started) / 1000 };
}

const normalize = (s) => s.replace(/\r\n/g, '\n').split('\n').map((l) => l.trimEnd()).join('\n').trimEnd();

for (const { id, dir } of methodDirs(ROOT)) {
  if (only.size && !only.has(id)) continue;
  const meta = readYaml(join(dir, 'meta.yaml'));
  if (meta.level !== 'full') continue;
  const files = listFiles(dir);
  for (const script of files.filter((f) => /^(examples|verify)\/[^/]+\.py$/.test(f))) {
    ran += 1;
    const res = run(dir, script);
    const tag = `${id}/${script}`;
    if (res.error) { errors.push(`${tag}: ${res.error.message}`); continue; }
    if (res.status !== 0) {
      errors.push(`${tag}: exit status ${res.status}\n${res.stdout}${res.stderr}`);
      continue;
    }
    if (script.startsWith('examples/')) {
      const expected = readFileSync(join(dir, script.replace(/\.py$/, '.expected.txt')), 'utf8');
      if (normalize(res.stdout) !== normalize(expected)) {
        errors.push(`${tag}: output differs from ${script.replace(/\.py$/, '.expected.txt')}\n--- got ---\n${res.stdout}`);
        continue;
      }
    }
    console.log(`ok   ${tag} (${res.seconds.toFixed(1)} s)`);
  }
}

report(`verify (${ran} scripts)`, errors);
