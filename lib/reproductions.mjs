// Reproductions: full-scale runs of a published claim, recorded under `reproductions` in
// meta.yaml (tier 2 evidence). CI does not run them; it checks the record.
//
// This is the only implementation of the status rules. The repository's checks use it, and
// the site and MCP server can bundle it to show the status beside the claim. It reads no
// files: the caller passes the method's current code_hash (scripts/code-hash.mjs).
//
// A run counts only if it has at least `seeds` seeds, one observed value per seed, and its mean
// over seeds lies in `accept` (inclusive). A run that does not is an error: the record is rejected.
// Status, from the runs whose code_hash matches the current code:
//   planned   no runs yet
//   verified  a maintainer's run matches
//   reported  a contributor's run matches, and no maintainer's run does
//   stale     there are runs, but none matches: the code changed since (a warning, not an error)

export const DEFAULT_SEEDS = 3;
export const REPRODUCTION_STATUSES = ['planned', 'reported', 'verified', 'stale'];

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

/** Mean of a run's observed values over its seeds, or null if there are none. */
export function runMean(run) {
  return Array.isArray(run?.observed) && run.observed.length ? mean(run.observed) : null;
}

/** Problems with one run of a reproduction record; empty if the run counts. */
export function runErrors(rep, run) {
  const out = [];
  const need = rep.seeds ?? DEFAULT_SEEDS;
  const seeds = run?.seeds ?? [];
  const observed = run?.observed ?? [];
  if (seeds.length < need) out.push(`has ${seeds.length} seed(s); at least ${need}`);
  if (observed.length !== seeds.length) out.push(`has ${observed.length} observed value(s) for ${seeds.length} seed(s); give one per seed`);
  const m = runMean(run);
  const [low, high] = rep.accept ?? [];
  if (m !== null && typeof low === 'number' && typeof high === 'number' && !(m >= low && m <= high)) {
    out.push(`mean ${+m.toPrecision(6)} over ${observed.length} seed(s) is outside accept [${low}, ${high}]; a run outside the range cannot be accepted`);
  }
  return out;
}

/** Problems with a reproduction record, as messages starting with "runs[i]" where they concern a run. */
export function reproductionErrors(rep) {
  const out = [];
  const [low, high] = rep.accept ?? [];
  if (typeof low === 'number' && typeof high === 'number' && low > high) out.push(`accept [${low}, ${high}] must have low <= high`);
  (rep.runs ?? []).forEach((run, i) => { for (const e of runErrors(rep, run)) out.push(`runs[${i}] ${e}`); });
  return out;
}

/** Status of a reproduction record, given the current code_hash of the method. */
export function reproductionStatus(rep, codeHash) {
  const runs = rep.runs ?? [];
  if (!runs.length) return 'planned';
  const current = runs.filter((r) => r.code_hash === codeHash && runErrors(rep, r).length === 0);
  if (current.some((r) => r.role === 'maintainer')) return 'verified';
  if (current.some((r) => r.role === 'contributor')) return 'reported';
  return 'stale';
}
