import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createControl } from '../server/control-runtime.mjs';
import { cleanDownload, cleanRepo, createModelSearch, searchQuery, searchWords } from '../server/model-search.mjs';

/* "Find models on Hugging Face": the host asks Control (`strata models search`) and checks what it is asked. Nothing is downloaded. */

const CONTROL = { dir: '/x/control', python: '/x/python', cli: '/x/strata.py', bundle: null };
function control(answer) {
  const calls = [];
  const run = async (args, options) => { calls.push({ args, options }); return answer(args, options); };
  return { calls, control: createControl({ control: CONTROL, run, env: {} }) };
}
const ROW = { repo: 'strata-engine/Qwen4-35B-A3B-Strata', url: 'https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata', official: true, strata_files: 4, gguf_files: 2,
  downloads: 900, license: 'apache-2.0', last_modified: '2026-11-02', gated: false };
const ANSWER = { schema_version: 1, ok: true, source: 'https://huggingface.co', repositories: [ROW], repository_count: 1, more: 0, complete: true, downloaded: false };

test('the words: split on spaces and commas, never an option, at most five', () => {
  assert.deepEqual(searchWords('  qwen4  gguf,q4 '), ['qwen4', 'gguf', 'q4']);
  assert.deepEqual(searchWords(''), []);
  assert.deepEqual(searchWords(undefined), []);
  assert.throws(() => searchWords('--official'), /letters, numbers/);
  assert.throws(() => searchWords('-x'), /letters, numbers/);
  assert.throws(() => searchWords('a/b'), /letters, numbers/);
  assert.throws(() => searchWords('a b c d e f'), /at most 5/);
  assert.throws(() => searchWords('x'.repeat(201)), /fewer words/);
});

test('the query of the page becomes the options of the call', () => {
  assert.deepEqual(searchQuery(new URLSearchParams('q=qwen4&official=1')), { words: ['qwen4'], official: true, all: false, limit: 30 });
  assert.deepEqual(searchQuery(new URLSearchParams('limit=500&all=yes')), { words: [], official: false, all: true, limit: 30 });
  assert.deepEqual(searchQuery({ limit: '7' }), { words: [], official: false, all: false, limit: 7 });
});

test('the search asks Control with the words after --, may reach the network, and returns its answer', async () => {
  const { calls, control: c } = control(async () => ({ code: 0, json: ANSWER, stderr: '' }));
  const result = await createModelSearch({ control: c }).search(new URLSearchParams('q=qwen4 gguf&official=1'));
  assert.deepEqual(calls[0].args, ['models', 'search', '--output', 'json', '--limit', '30', '--official', '--', 'qwen4', 'gguf']);
  assert.equal(calls[0].options.acquire, true);
  assert.equal(result.repositories[0].repo, ROW.repo);
  assert.equal(result.ok, undefined);
  assert.equal(result.downloaded, false);
});

test('a list that could not be read is a sentence from Control', async () => {
  const { control: c } = control(async () => ({ code: 5, json: { schema_version: 1, ok: false, error: { code: 5, message: 'huggingface.co did not answer within 12 seconds' } }, stderr: '' }));
  await assert.rejects(createModelSearch({ control: c }).search({}), /did not answer within 12 seconds/);
  const { control: quiet } = control(async () => ({ code: 1, json: null, stderr: '' }));
  await assert.rejects(createModelSearch({ control: quiet }).search({}), /could not be read/);
});

test('a source checkout has no Control: it says so', async () => {
  await assert.rejects(async () => createModelSearch({ control: null }).search({}), /part of the Strata app/);
});

test('the route and the button are wired', () => {
  const index = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  assert.match(index, /path==='\/api\/native\/models\/search'&&method==='GET'/);
  const models = readFileSync(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
  assert.match(models, /<HubModelSearch open=\{hub\}/);
  assert.equal(models.match(/onClick=\{\(\) => setHub\(true\)\}|setHub\(true\); \}/g)?.length, 2, 'the Models screen and the Manage models dialog');
});

/* Choosing a size and downloading it: the host checks the repository, the commit and the size, then Control reads the files again at that commit. */
const SHA = 'a'.repeat(40);
const FILES = { schema_version: 1, ok: true, repo: 'someone/Model-GGUF', url: 'https://huggingface.co/someone/Model-GGUF', revision: SHA, official: false, gated: false, license: 'mit',
  no_download: null, sizes: [{ id: 'Model-Q4_K_M.gguf', title: 'Q4_K_M', name: 'Model-Q4_K_M.gguf', kind: 'gguf', parts: 1, bytes: 10, offered: true, why_not: null, why: null, missing: 0 }],
  picture_readers: [], complete: true, downloaded: false };

test('a repository name is owner/name, nothing else', () => {
  assert.equal(cleanRepo(' someone/Model-GGUF '), 'someone/Model-GGUF');
  for (const bad of ['', 'model', 'a/b/c', '../x', '-a/b', 'a/-b', 'a b/c', 'https://huggingface.co/a/b', undefined])
    assert.throws(() => cleanRepo(bad), /owner\/name/, String(bad));
});

test('a download names a commit and a size from the list', () => {
  assert.deepEqual(cleanDownload({ repo: 'someone/Model-GGUF', revision: SHA, choice: 'Q4/Model-Q4_K_M-00001-of-00002.gguf' }),
    { repo: 'someone/Model-GGUF', revision: SHA, choice: 'Q4/Model-Q4_K_M-00001-of-00002.gguf' });
  assert.throws(() => cleanDownload({ repo: 'someone/Model-GGUF', revision: 'main', choice: 'a.gguf' }), /List the sizes again/);
  for (const choice of ['', '../a.gguf', 'a/../b.gguf', '-x', '/abs.gguf', 'a b.gguf'])
    assert.throws(() => cleanDownload({ repo: 'someone/Model-GGUF', revision: SHA, choice }), /Choose a size/, choice);
});

test('the sizes come from Control, which may reach the network', async () => {
  const { calls, control: c } = control(async () => ({ code: 0, json: FILES, stderr: '' }));
  const got = await createModelSearch({ control: c }).files('someone/Model-GGUF');
  assert.deepEqual(calls[0].args, ['models', 'files', 'someone/Model-GGUF', '--output', 'json']);
  assert.equal(calls[0].options.acquire, true);
  assert.equal(got.sizes[0].title, 'Q4_K_M');
  assert.equal(got.ok, undefined);
  await assert.rejects(async () => createModelSearch({ control: c }).files('--help'), /owner\/name/);
  assert.equal(calls.length, 1);
});

test('the download goes to the models folder, tied to this app', async () => {
  const { calls, control: c } = control(async () => ({ code: 0, json: { schema_version: 1, ok: true, item: { id: 'd1', state: 'queued' }, folder: '/m/someone--Model-GGUF', first: '/m/someone--Model-GGUF/Model-Q4_K_M.gguf' }, stderr: '' }));
  const search = createModelSearch({ control: c, folder: () => '/m' });
  const got = await search.download({ repo: 'someone/Model-GGUF', revision: SHA, choice: 'Model-Q4_K_M.gguf', dest: '/elsewhere' });
  assert.deepEqual(calls[0].args, ['downloads', 'add-hub', 'someone/Model-GGUF', '--revision', SHA, '--choice', 'Model-Q4_K_M.gguf', '--dest', '/m', '--owner-pid', String(process.pid), '--output', 'json']);
  assert.equal(calls[0].options.acquire, true);
  assert.deepEqual(got, { item: { id: 'd1', state: 'queued' }, folder: '/m/someone--Model-GGUF', first: '/m/someone--Model-GGUF/Model-Q4_K_M.gguf' });
  await assert.rejects(async () => createModelSearch({ control: c }).download({ repo: 'someone/Model-GGUF', revision: SHA, choice: 'Model-Q4_K_M.gguf' }), /models folder/);
});

test('a size Control refuses is its sentence, with its exit code', async () => {
  const { control: c } = control(async () => ({ code: 5, json: { schema_version: 1, ok: false, error: { code: 5, message: 'Q4_K_M needs 11.0 GB free in /m' } }, stderr: '' }));
  await assert.rejects(createModelSearch({ control: c, folder: () => '/m' }).download({ repo: 'someone/Model-GGUF', revision: SHA, choice: 'Model-Q4_K_M.gguf' }),
    e => /needs 11.0 GB free/.test(e.message) && e.exitCode === 5);
});

test('the size routes and the size view are wired', () => {
  const index = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  assert.match(index, /path==='\/api\/native\/models\/files'&&method==='GET'/);
  assert.match(index, /path==='\/api\/native\/models\/download'&&method==='POST'/);
  const dialog = readFileSync(new URL('../src/components/HubModelSearch.tsx', import.meta.url), 'utf8');
  assert.match(dialog, /\/api\/native\/models\/files\?repo=/);
  assert.match(dialog, /'\/api\/native\/models\/download', \{ repo: files\.repo, revision: files\.revision, choice: size\.id \}/);
  assert.match(dialog, /<DownloadRow item=\{item\}/);
});

/* A Loop file (Qwen4-35B-A3B-Loop.safetensors) is optional: Control lists it apart (`loop_files`) and still offers the sizes, and the size view says it is not downloaded. */
test('a Loop file in the repository is said to be left out, in every language', () => {
  const dialog = readFileSync(new URL('../src/components/HubModelSearch.tsx', import.meta.url), 'utf8');
  assert.match(dialog, /files\?\.loop_files\?\.length && !files\.no_download && !queued \? <p className="xs muted">\{tr\("Its Loop file \(\{0\}\) is not included\.", \[files\.loop_files\.map\(f => f\.name\)\.join\(', '\)\]\)\}/);
  const said = lang => Object.entries(JSON.parse(readFileSync(new URL(`../src/locales/files-${lang}.json`, import.meta.url), 'utf8')));
  const [id] = said('en').find(([, text]) => text === 'Its Loop file ({0}) is not included.') ?? [];
  assert.ok(id, 'the sentence is in the English catalog');
  for (const lang of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) {
    const text = Object.fromEntries(said(lang))[id];
    assert.match(text, /Loop/, `${lang}: Loop keeps its name`);
    assert.match(text, /\{0\}/, lang);
    assert.notEqual(text, 'Its Loop file ({0}) is not included.', `${lang} is translated`);
  }
});
