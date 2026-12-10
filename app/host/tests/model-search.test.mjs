import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createControl } from '../server/control-runtime.mjs';
import { createModelSearch, searchQuery, searchWords } from '../server/model-search.mjs';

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
