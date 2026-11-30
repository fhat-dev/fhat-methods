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
// Unknown rule types are rejected instead of ignored, so a newer method can never be
// judged by an older engine that silently skips its conditions.
// No dependencies: runs in Node and in Cloudflare Workers.

export const RULE_TYPES = ['requires', 'excludes', 'good_for'];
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
}

/** Throw if a method's applicability for this category is malformed. */
export function checkApplicability(category, applicability, where = 'applicability') {
  const byId = new Map(category.features.map((f) => [f.id, f]));
  for (const [rule, conditions] of Object.entries(applicability ?? {})) {
    if (!RULE_TYPES.includes(rule)) throw new Error(`${where}: unknown rule "${rule}"; supported: ${RULE_TYPES.join(', ')}`);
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
  for (const [id, values] of Object.entries(app.good_for ?? {})) {
    if (known(id) && values.includes(features[id])) reasons.push({ feature: id, value: features[id] });
  }
  return { excluded, assumptions, reasons, score: reasons.length };
}

function rank(category, methods, features) {
  const tie = category.tie_break;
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
    else candidates.push({ id: m.id, score: j.score, reasons: j.reasons, assumptions: j.assumptions, _cost: cost(m), _name: m.name ?? m.id });
  }
  candidates.sort((a, b) => b.score - a.score || a._cost - b._cost || a._name.localeCompare(b._name));
  return { candidates: candidates.map(({ _cost, _name, ...c }) => c), excluded };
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
  const base = rank(category, methods, features);
  const top = base.candidates[0]?.id;
  const set = base.candidates.map((c) => c.id).sort().join();
  const decisive = [];
  for (const f of category.features) {
    if (features[f.id] !== undefined && features[f.id] !== UNKNOWN) continue;
    const outcomes = f.values.map((v) => {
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
  return {
    category: category.id,
    candidates: base.candidates,
    excluded: base.excluded,
    decisive_unknowns: decisive,
    none_fit: base.candidates.length === 0,
    not_covered: category.not_covered ?? [],
  };
}
