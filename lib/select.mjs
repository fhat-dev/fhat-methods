// Choosing methods within one category from a filled-in problem form.
//
// This is the only implementation of the selection rules. The repository's checks
// use it to test every method's examples, and the fhat.dev MCP server bundles the
// copy from the pinned commit, so what CI tests is what runs online.
//
// Rules in a method's applicability (per category):
//   requires: { feature: [values] }  known and not listed  -> excluded; unknown -> kept, noted as an assumption
//   excludes: { feature: [values] }  known and listed      -> excluded
//   good_for: { feature: [values] }  known and listed      -> +1, reported as a reason
//   excludes_when: [ { feature: [values], ... } ]  every feature of one set known and listed -> excluded
//                                                 (conditions that only apply together)
// Unknown rule types are rejected instead of ignored, so a newer method can never be
// judged by an older engine that silently skips its conditions.
//
// Optional category settings:
//   default_order: [method ids]   preference when scores tie (from the category's guide)
//   tie_break: attribute          then smaller value first (e.g. evaluations per step)
//   incompatible: [ { feature: [values], ... } ]   combinations that cannot occur together
//   not_covered[].when: [ { feature: [values], ... } ]   any set fully matched -> reported
//   not_covered[].exclusive: true  only methods listed in unless_with may satisfy a match
//   not_covered[].unless_with     methods that cover the matched problem if ranked first
//   not_covered[].only_with       show and apply the entry when one of these methods is visible
// No dependencies: runs in Node and in Cloudflare Workers.

export const RULE_TYPES = ['requires', 'excludes', 'good_for', 'excludes_when'];
export const UNKNOWN = 'unknown';

/** Throw if `features` uses a feature or value the category does not define. */
export function checkFeatures(category, features) {
  const byId = new Map(category.features.map((f) => [f.id, f]));
  for (const [id, value] of Object.entries(features ?? {})) {
    const feature = byId.get(id);
    if (!feature) throw new Error(`unknown feature "${id}" for category ${category.id}; features: ${[...byId.keys()].join(', ')}`);
    if (value !== UNKNOWN && !feature.values.some((v) => v.id === value)) {
      throw new Error(`feature "${id}" has no value "${value}"; values: ${feature.values.map((v) => v.id).join(', ')}, ${UNKNOWN}`);
    }
  }
  const clash = incompatibleWith(category, features);
  if (clash) throw new Error(`inconsistent answers: ${Object.entries(clash).map(([f, v]) => `${f}=${features[f]}`).join(' with ')} cannot occur together (${category.id}); check the form`);
}

const isKnown = (features, id) => features?.[id] !== undefined && features[id] !== UNKNOWN;
/** True when every feature in `set` is known and has one of the listed values. */
const matches = (set, features) => Object.entries(set).every(([id, values]) => isKnown(features, id) && values.includes(features[id]));
/** The first incompatible combination matched by `features`, if any. */
export function incompatibleWith(category, features) {
  return (category.incompatible ?? []).find((set) => matches(set, features)) ?? null;
}
/** not_covered entries whose `when` conditions match the features. */
export function notCoveredMatches(category, features, eligible = new Set()) {
  return (category.not_covered ?? []).filter((n) =>
    (n.when ?? []).some((set) => matches(set, features))
    && !(n.unless_with ?? []).some((id) => eligible.has(id)));
}

/** Throw if a method's applicability for this category is malformed. */
export function checkApplicability(category, applicability, where = 'applicability') {
  const byId = new Map(category.features.map((f) => [f.id, f]));
  const checkSet = (set, at) => {
    if (!set || typeof set !== 'object' || Array.isArray(set) || !Object.keys(set).length) throw new Error(`${at}: needs at least one feature`);
    for (const [id, values] of Object.entries(set)) {
      const feature = byId.get(id);
      if (!feature) throw new Error(`${at}: unknown feature "${id}"`);
      if (!Array.isArray(values) || values.length === 0) throw new Error(`${at}.${id}: needs a non-empty list of values`);
      for (const v of values) if (!feature.values.some((x) => x.id === v)) throw new Error(`${at}.${id}: unknown value "${v}"`);
    }
  };
  for (const [rule, conditions] of Object.entries(applicability ?? {})) {
    if (!RULE_TYPES.includes(rule)) throw new Error(`${where}: unknown rule "${rule}"; supported: ${RULE_TYPES.join(', ')}`);
    if (rule === 'excludes_when') {
      if (!Array.isArray(conditions) || !conditions.length) throw new Error(`${where}.excludes_when: needs a list of feature sets`);
      conditions.forEach((set, i) => checkSet(set, `${where}.excludes_when[${i}]`));
      continue;
    }
    for (const [id, values] of Object.entries(conditions ?? {})) {
      const feature = byId.get(id);
      if (!feature) throw new Error(`${where}.${rule}: unknown feature "${id}"`);
      if (!Array.isArray(values) || values.length === 0) throw new Error(`${where}.${rule}.${id}: needs a non-empty list of values`);
      for (const v of values) if (!feature.values.some((x) => x.id === v)) throw new Error(`${where}.${rule}.${id}: unknown value "${v}"`);
    }
  }
}

function judge(method, category, features) {
  const app = method.applicability?.[category.id] ?? {};
  checkApplicability(category, app, `${method.id}.applicability.${category.id}`);
  const known = (id) => features[id] !== undefined && features[id] !== UNKNOWN;
  const excluded = [];
  const assumptions = [];
  const reasons = [];
  for (const [id, values] of Object.entries(app.requires ?? {})) {
    if (!known(id)) assumptions.push({ feature: id, assumed: values });
    else if (!values.includes(features[id])) excluded.push({ feature: id, value: features[id], rule: 'requires', values });
  }
  for (const [id, values] of Object.entries(app.excludes ?? {})) {
    if (known(id) && values.includes(features[id])) excluded.push({ feature: id, value: features[id], rule: 'excludes', values });
  }
  for (const set of app.excludes_when ?? []) {
    if (matches(set, features)) excluded.push({ rule: 'excludes_when', features: Object.fromEntries(Object.keys(set).map((id) => [id, features[id]])) });
  }
  for (const [id, values] of Object.entries(app.good_for ?? {})) {
    if (known(id) && values.includes(features[id])) reasons.push({ feature: id, value: features[id] });
  }
  return { excluded, assumptions, reasons, score: reasons.length };
}

function coverageReason(entry, features) {
  const set = entry.when.find((w) => matches(w, features));
  return { rule: 'not_covered', problem: entry.problem, features: Object.fromEntries(Object.keys(set).map((id) => [id, features[id]])) };
}

function rank(category, methods, features) {
  const tie = category.tie_break;
  const order = category.default_order ?? [];
  const pref = (m) => (order.includes(m.id) ? order.indexOf(m.id) : order.length);
  const cost = (m) => {
    const v = tie ? m.attributes?.[category.id]?.[tie] : undefined;
    return typeof v === 'number' ? v : Number.POSITIVE_INFINITY;
  };
  const candidates = [];
  const excluded = [];
  for (const m of methods) {
    if (!(m.categories ?? []).includes(category.id)) continue;
    const j = judge(m, category, features);
    if (j.excluded.length) excluded.push({ id: m.id, because: j.excluded });
    else candidates.push({ id: m.id, score: j.score, reasons: j.reasons, assumptions: j.assumptions, _pref: pref(m), _cost: cost(m), _name: m.name ?? m.id });
  }
  const coverage = notCoveredMatches(category, features);
  const requirements = coverage.filter((n) => n.exclusive);
  const eligible = candidates.filter((candidate) => {
    const unmet = requirements.find((n) => !n.unless_with?.includes(candidate.id));
    if (!unmet) return true;
    excluded.push({ id: candidate.id, because: [coverageReason(unmet, features)] });
    return false;
  });
  if (!eligible.length && requirements.length) {
    const unmet = requirements.find((n) => !candidates.some((m) => n.unless_with?.includes(m.id)));
    const reason = coverageReason(unmet ?? requirements[0], features);
    return {
      candidates: [],
      excluded: methods.filter((m) => m.categories?.includes(category.id)).map((m) => ({ id: m.id, because: [reason] })),
      outside: coverage,
    };
  }
  eligible.sort((a, b) => b.score - a.score || a._pref - b._pref || a._cost - b._cost || a._name.localeCompare(b._name));
  // Report a soft coverage gap whenever the leading recommendation leaves it open.
  const outside = coverage.filter((n) => !n.exclusive && !n.unless_with?.includes(eligible[0]?.id));
  return { candidates: eligible.map(({ _pref, _cost, _name, ...c }) => c), excluded, outside };
}

/**
 * Rank the methods of `category` for a problem described by `features`
 * ({ featureId: valueId | "unknown" }; missing features count as unknown).
 * Returns candidates (best first, with reasons and the assumptions made for
 * unknown required features), excluded methods with the rule that excluded them,
 * and the unknown features whose answer would change the result, most decisive first.
 */
export function selectMethods(category, methods, features = {}) {
  checkFeatures(category, features);
  const visible = new Set(methods.filter((m) => m.categories?.includes(category.id)).map((m) => m.id));
  const coverage = (category.not_covered ?? []).filter((n) => !n.only_with || n.only_with.some((id) => visible.has(id)));
  category = { ...category, not_covered: coverage };
  const base = rank(category, methods, features);
  const top = base.candidates[0]?.id ?? null;
  const set = base.candidates.map((c) => c.id).sort().join();
  const decisive = [];
  for (const f of category.features) {
    if (features[f.id] !== undefined && features[f.id] !== UNKNOWN) continue;
    const outcomes = f.values.filter((v) => !incompatibleWith(category, { ...features, [f.id]: v.id })).map((v) => {
      const r = rank(category, methods, { ...features, [f.id]: v.id });
      return { value: v.id, label: v.label, top: r.candidates[0]?.id ?? null, candidates: r.candidates.map((c) => c.id) };
    });
    const changesTop = outcomes.filter((o) => o.top !== top).length;
    const changesSet = outcomes.filter((o) => o.candidates.slice().sort().join() !== set).length;
    if (changesTop || changesSet) {
      decisive.push({ feature: f.id, question: f.question, changes_top: changesTop, changes_candidates: changesSet, outcomes: outcomes.map(({ value, label, top: t }) => ({ value, label, top: t })) });
    }
  }
  decisive.sort((a, b) => b.changes_top - a.changes_top || b.changes_candidates - a.changes_candidates);
  const [first, second] = base.candidates;
  const confidence = !first ? 'none' : first.score === 0 ? 'no-signal' : second && second.score === first.score ? 'tie' : 'clear';
  // Candidates with equal scores share a tier. Within a tier the order is only the
  // guide's default; a tie is reported as a tie and left to the agent to resolve.
  let tier = 0;
  const tiered = base.candidates.map((c, i, all) => ({ ...c, tier: i > 0 && c.score === all[i - 1].score ? tier : ++tier }));
  const scored = tiered.filter((c) => c.score > 0);
  const coverageSummary = ({ when, unless_with, only_with, ...entry }) => entry;
  const outside = base.outside.map(coverageSummary);
  // When nothing fits, which single change of an answer would give candidates?
  // Features of a matched exclusive not_covered set come first; then any other known feature.
  const relaxations = [];
  if (!base.candidates.length) {
    const exclusiveSet = base.outside.filter((n) => n.exclusive).flatMap((n) => n.when.filter((w) => matches(w, features)));
    const first = [...new Set(exclusiveSet.flatMap((w) => Object.keys(w)))];
    const rest = category.features.map((f) => f.id).filter((id) => isKnown(features, id) && !first.includes(id));
    for (const id of [...first, ...rest]) {
      const f = category.features.find((x) => x.id === id);
      for (const v of f.values) {
        if (v.id === features[id]) continue;
        const changed = { ...features, [id]: v.id };
        if (incompatibleWith(category, changed)) continue;
        const r = rank(category, methods, changed);
        if (r.candidates.length) relaxations.push({ feature: id, from: features[id], to: v.id, label: v.label, top: r.candidates[0].id });
      }
    }
    // Prefer changes that let a method satisfy the original hard requirements.
    const coveredRequirements = base.outside.filter((n) => n.exclusive && n.unless_with?.length);
    const keepsRequirements = ({ top }) => coveredRequirements.every((n) => n.unless_with.includes(top));
    relaxations.sort((a, b) => Number(keepsRequirements(b)) - Number(keepsRequirements(a)));
  }
  return {
    category: category.id,
    confidence,
    top_tier: tiered.filter((c) => c.tier === 1).map((c) => c.id),
    candidates: scored.length ? scored : tiered,
    others: scored.length ? tiered.filter((c) => c.score === 0) : [],
    excluded: base.excluded,
    decisive_unknowns: decisive,
    none_fit: base.candidates.length === 0,
    relaxations,
    outside_library: outside,
    // The full not_covered list only when nothing fits and no entry matched the form.
    not_covered: base.candidates.length === 0 && !outside.length ? coverage.map(coverageSummary) : [],
  };
}
