// Method attributes as defined by each category file: validation, the one-line key
// facts, and comparison-table cells. Shared by the repository checks and the site.
// No dependencies.

const TYPES = ['boolean', 'order', 'count', 'enum', 'list', 'text'];
export const VARIES = 'varies';

/** Problems with one method's attribute values for a category, as strings. */
export function attributeErrors(category, values) {
  const errors = [];
  const specs = new Map(category.attributes.map((a) => [a.id, a]));
  for (const key of Object.keys(values ?? {})) if (!specs.has(key)) errors.push(`unknown attribute "${key}"`);
  for (const a of category.attributes) {
    if (!TYPES.includes(a.type)) { errors.push(`category attribute "${a.id}" has unknown type "${a.type}"`); continue; }
    const v = values?.[a.id];
    if (v === undefined) { if (a.required !== false) errors.push(`missing attribute "${a.id}"`); continue; }
    if (v === null) { if (!a.nullable) errors.push(`attribute "${a.id}" cannot be null`); continue; }
    // "varies": the value is not a property of the method (for example set by training or
    // by the user's choice). Only where the category allows it, and only with its note.
    if (v === VARIES) {
      if (!a.varies_label) errors.push(`attribute "${a.id}" cannot be "${VARIES}"`);
      else if (typeof values?.[a.varies_note] !== 'string' || !values[a.varies_note].trim()) errors.push(`attribute "${a.id}" is "${VARIES}", so ${a.varies_note} must say what it depends on`);
      continue;
    }
    const bad = (what) => errors.push(`attribute "${a.id}" must be ${what}`);
    switch (a.type) {
      case 'boolean': if (typeof v !== 'boolean') bad('true or false'); break;
      case 'count': if (!Number.isInteger(v) || v < 1) bad('a positive integer'); break;
      case 'order': if (!(Number.isInteger(v) && v >= 1) && !(typeof v === 'string' && /^[0-9]+\([0-9]+\)$/.test(v))) bad('a positive integer or an embedded pair like "5(4)"'); break;
      case 'enum': if (!a.values.includes(v)) bad(`one of ${a.values.join(', ')}`); break;
      case 'list': if (!Array.isArray(v) || !v.length || v.some((x) => !a.values.includes(x))) bad(`a non-empty list of ${a.values.join(', ')}`); break;
      case 'text': if (typeof v !== 'string' || !v.trim()) bad('non-empty text'); break;
    }
  }
  return errors;
}

const words = (s) => String(s).replace(/-/g, ' ');
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** The distinctive properties as short phrases, in the category's attribute order. */
export function keyFacts(category, values) {
  const out = [];
  for (const a of category.attributes) {
    const v = values?.[a.id];
    if (v === undefined) continue;
    if (v === VARIES) {
      if (a.fact_varies) out.push(a.fact_varies);
    } else if (a.type === 'boolean') {
      if (v && a.fact_true) out.push(a.fact_true);
      if (!v && a.fact_false) out.push(a.fact_false);
    } else if (v === null) {
      if (a.fact_null) out.push(a.fact_null);
    } else if (a.type === 'list') {
      if (a.fact) for (const x of v) out.push(capital(words(x)));
    } else if (a.fact && !(a.fact_skip ?? []).includes(v)) {
      out.push(v === 1 && a.fact_one ? a.fact_one : a.fact.replace('{}', String(v)));
    }
  }
  return out;
}

/** Columns of the comparison table: [label, value -> text]. */
export function compareColumns(category) {
  return category.attributes
    .filter((a) => a.compare !== false)
    .map((a) => [a.label, (values) => {
      const v = values?.[a.id];
      if (v === undefined) return '';
      if (v === null) return a.null_label ?? '';
      if (v === VARIES) return a.varies_label ?? '';
      if (a.type === 'boolean') return v ? 'yes' : 'no';
      if (a.type === 'list') return v.map(words).join(', ');
      return String(v);
    }]);
}

/**
 * Attributes with a `spec` in the category file, as labelled fields for display:
 * [{ label, text, math, sup }] where the text may carry one exponent (`sup`).
 * `format`: {} is the value, ^{} the value as an exponent (omitted when 1); for an
 * embedded pair such as "5(4)" the leading order is used.
 */
export function specFields(category, values) {
  const out = [];
  for (const a of category.attributes) {
    if (!a.spec) continue;
    const v = values?.[a.id];
    if (v === undefined) continue;
    if (v === null) { if (a.spec.none) out.push({ label: a.spec.label, text: a.spec.none, after: "", math: false, sup: null }); continue; }
    if (v === VARIES) { out.push({ label: a.spec.label, text: a.spec.varies ?? a.varies_label, after: '', math: false, sup: null }); continue; }
    const lead = typeof v === 'string' ? (/^[0-9]+/.exec(v) ?? [v])[0] : String(v);
    const [before, after = ''] = a.spec.format.split('^{}');
    const hasSup = a.spec.format.includes('^{}');
    const sup = hasSup && lead !== '1' ? lead : null;
    out.push({ label: a.spec.label, text: hasSup ? before : a.spec.format.replace('{}', String(v)), after: hasSup ? after : '', math: Boolean(a.spec.math), sup });
  }
  return out;
}

/** Key facts of the attributes that have no spec field. */
export function restFacts(category, values) {
  const shown = new Set(category.attributes.filter((a) => a.spec).map((a) => a.id));
  return keyFacts({ ...category, attributes: category.attributes.filter((a) => !shown.has(a.id)) }, values);
}
