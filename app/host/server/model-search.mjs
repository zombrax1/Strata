/**
 * "Find models on Hugging Face" in the Models screen: a thin layer over Strata Control (`strata models search`), as downloads.mjs is over
 * `strata scan` / `strata downloads`. Control reads the public model list and answers with the repositories that carry the tag `strata` or have
 * "strata" in their name; the host checks the request and hands the answer to the page. Nothing is downloaded, installed or written.
 *
 * Only the installed app has Control (`control` is null in a source checkout).
 */

const MAX_WORDS = 5;
const WORD = /^[A-Za-z0-9][A-Za-z0-9._+]{0,39}$/;   // never starts with "-": a word is never read as an option of the command
export const MAX_LIMIT = 100;

/** The search words of a query typed in the page: split on spaces and commas, at most MAX_WORDS. Throws a sentence. */
export function searchWords(query) {
  const text = typeof query === 'string' ? query.trim() : '';
  if (text.length > 200) throw new Error('Use fewer words.');
  const words = text ? text.split(/[\s,]+/).filter(Boolean) : [];
  if (words.length > MAX_WORDS) throw new Error(`Use at most ${MAX_WORDS} words.`);
  for (const w of words) if (!WORD.test(w)) throw new Error('Use letters, numbers, dots and dashes in the search words.');
  return words;
}

const flag = value => ['1', 'true', 'yes', 'on'].includes(String(value ?? '').trim().toLowerCase());

/** The query of GET /api/native/models/search (q, official, all, limit) as the options of `control.modelsSearch`. Throws a sentence. */
export function searchQuery(params) {
  const get = name => (typeof params?.get === 'function' ? params.get(name) : params?.[name]) ?? null;
  const n = Number(get('limit') ?? 30);
  return { words: searchWords(get('q') ?? ''), official: flag(get('official')), all: flag(get('all')), limit: Number.isInteger(n) && n >= 1 && n <= MAX_LIMIT ? n : 30 };
}

export function createModelSearch({ control }) {
  const need = () => { if (!control) throw new Error('This is part of the Strata app.'); return control; };
  return {
    search(params) { return need().modelsSearch(searchQuery(params)); },
  };
}
