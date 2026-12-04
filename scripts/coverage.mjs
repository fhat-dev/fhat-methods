// Category coverage: every fully answered problem form must either give at least one
// candidate method or be explained by a not_covered entry; every question needs help
// text; every question should be used by some method rule or not_covered entry.
// Unknown answers only relax the rules, so checking every fully answered form is enough.
import { selectMethods, incompatibleWith } from '../lib/select.mjs';

const MAX_FORMS = 500_000;

function* forms(features, prefix = {}) {
  if (!features.length) { yield prefix; return; }
  const [first, ...rest] = features;
  for (const v of first.values) yield* forms(rest, { ...prefix, [first.id]: v.id });
}

function usedValues(category, methods, { preferences = true } = {}) {
  const used = new Set();
  const addSet = (set) => { for (const [id, values] of Object.entries(set ?? {})) for (const v of values) used.add(`${id}=${v}`); };
  for (const m of methods) {
    const app = m.applicability?.[category.id];
    if (!app) continue;
    addSet(app.requires); addSet(app.excludes);
    if (preferences) addSet(app.good_for);
    for (const set of app.excludes_when ?? []) addSet(set);
  }
  for (const n of category.not_covered ?? []) for (const set of n.when ?? []) addSet(set);
  for (const set of category.incompatible ?? []) addSet(set);
  return used;
}

/** Return { errors, warnings } for one category and the methods that list it. */
export function categoryCoverage(category, allMethods) {
  const errors = [];
  const warnings = [];
  const methods = allMethods.filter((m) => (m.categories ?? []).includes(category.id));
  for (const f of category.features ?? []) {
    if (typeof f.help !== 'string' || !f.help.trim()) errors.push(`feature "${f.id}" needs help text telling a user how to answer it from their own data`);
  }
  const used = usedValues(category, methods);
  for (const f of category.features ?? []) {
    if (!f.values.some((v) => used.has(`${f.id}=${v.id}`))) warnings.push(`feature "${f.id}" is not used by any method rule or not_covered entry, so its answer changes nothing; add it with the method that needs it`);
  }
  // Whether a form has a candidate or an explanation depends only on requires, excludes,
  // excludes_when, not_covered and incompatible (good_for only reorders). Values these do not
  // mention behave identically, so one representative per feature keeps the enumeration small.
  const deciding = usedValues(category, methods, { preferences: false });
  const reduced = (category.features ?? []).map((f) => {
    const named = f.values.filter((v) => deciding.has(`${f.id}=${v.id}`));
    const other = f.values.find((v) => !deciding.has(`${f.id}=${v.id}`));
    return { id: f.id, values: other ? [...named, other] : named };
  });
  const total = reduced.reduce((n, f) => n * f.values.length, 1);
  if (total > MAX_FORMS) {
    warnings.push(`${total} distinct answer combinations exceed ${MAX_FORMS}; coverage was not enumerated`);
    return { errors, warnings };
  }
  const unexplained = [];
  for (const form of forms(reduced)) {
    if (incompatibleWith(category, form)) continue;
    const r = selectMethods(category, methods, form);
    if (r.none_fit && !r.outside_library.length) unexplained.push(form);
  }
  if (unexplained.length) {
    const show = unexplained.slice(0, 3).map((f) => Object.entries(f).map(([k, v]) => `${k}=${v}`).join(' ')).join('; ');
    errors.push(`${unexplained.length} of ${total} distinct answer combinations give no method and no not_covered explanation, e.g. ${show}`);
  }
  return { errors, warnings };
}
