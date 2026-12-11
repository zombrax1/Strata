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

const REPO = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
const REVISION = /^[0-9a-f]{40}$/;
const CHOICE = /^[A-Za-z0-9][A-Za-z0-9._+\/-]{0,399}$/;

/** A repository name from the page (owner/name). Throws a sentence. */
export function cleanRepo(value) {
  const text = typeof value === 'string' ? value.trim() : '';
  if (!REPO.test(text)) throw new Error('That is not a Hugging Face repository name (owner/name).');
  return text;
}

/** The download the page asks for: a repository, the commit it was listed at, and the id of a size. Nothing about sizes or hashes is taken from it. */
export function cleanDownload(body) {
  const repo = cleanRepo(body?.repo);
  const revision = typeof body?.revision === 'string' ? body.revision.trim() : '';
  if (!REVISION.test(revision)) throw new Error('List the sizes again, then choose one.');
  const choice = typeof body?.choice === 'string' ? body.choice : '';
  if (!CHOICE.test(choice) || choice.split('/').some(p => p === '..' || p === '.')) throw new Error('Choose a size from the list.');
  return { repo, revision, choice };
}

export function createModelSearch({ control, folder = () => null }) {
  const need = () => { if (!control) throw new Error('This is part of the Strata app.'); return control; };
  return {
    search(params) { return need().modelsSearch(searchQuery(params)); },
    files(repo) { return need().modelFiles(cleanRepo(repo)); },
    /** Queue the size in the models folder the app downloads into (the same folder the Models screen shows). */
    download(body) {
      const pick = cleanDownload(body), dest = folder();
      if (!dest) throw new Error('Choose a models folder first.');
      return need().downloadsAddHub({ ...pick, dest });
    },
  };
}
