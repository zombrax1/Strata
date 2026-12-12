import { localeTag, tr } from '../lib/i18n';
import { useEffect, useState } from 'react';
import { Btn, Dialog, ErrorNotice, Icon } from './ui';
import { api } from '../lib/client';
import { openExternal } from '../lib/open-external';
import { DownloadRow } from './DownloadsPanel';
import { bytesLabel, downloadAction, refreshDownloads, useDownloads, type DownloadItem } from '../lib/files';
import { useNative } from '../lib/native';

/** One repository of `strata models search` (terminal/strata_cli/models_search.py `row`). */
export interface HubRepository {
    repo: string;
    url: string;
    official: boolean;
    strata_files: number | null;
    gguf_files: number | null;
    downloads: number;
    license: string | null;
    last_modified: string | null;
    gated: boolean;
    /** The architecture of its GGUF files as Hugging Face reports it, and whether Strata runs it (null: not reported). */
    architecture?: string | null;
    runs?: boolean | null;
}
export interface HubSearchResult {
    source: string;
    repositories: HubRepository[];
    more: number;
    /** Repositories left out because they hold a kind of model Strata does not run. */
    hidden_not_runnable?: number;
    complete?: boolean;
}

/** The address the page asks the host: the words and the "only Strata's own" switch. */
export const searchPath = (query: string, official: boolean) => {
    const params = new URLSearchParams();
    if (query.trim())
        params.set('q', query.trim());
    if (official)
        params.set('official', '1');
    const text = params.toString();
    return `/api/native/models/search${text ? `?${text}` : ''}`;
};

/** One size of a repository (`strata models files`, terminal/strata_cli/hub_files.py `choices`). */
export interface HubSize {
    id: string;
    title: string;
    name: string;
    kind: 'gguf' | 'strata';
    parts: number;
    bytes: number;
    offered: boolean;
    why_not: string | null;
    why: 'parts' | 'hash' | 'arch' | 'unread' | null;
    /** `general.architecture` from the first bytes of its .gguf file, and whether Strata runs that kind of model (null: not read). */
    architecture?: string | null;
    runs?: boolean | null;
    missing: number;
    /** The files a model needs beside it and that come with this size (its per-layer embeddings table); `bytes` above counts them. */
    with?: { id: string; name: string; role: 'ple'; bytes: number; parts: number }[];
}
export interface HubFiles {
    repo: string;
    url: string;
    revision: string;
    official: boolean;
    gated: boolean;
    license: string | null;
    no_download: 'own' | 'gated' | 'layout' | null;
    other_files?: string[];
    sizes: HubSize[];
    picture_readers: { name: string; bytes: number }[];
    draft_layers?: { name: string; bytes: number }[];
    /** The Loop adapters in the repository (a Qwen4-family model's optional .safetensors file): listed apart, not downloaded with a size. */
    loop_files?: { name: string; bytes: number }[];
    complete: boolean;
}

/** "12 .strata · 1 .gguf": file types, the same in every language. */
export const fileCounts = (r: HubRepository) => r.strata_files === null ? '' : [[r.strata_files, '.strata'], [r.gguf_files ?? 0, '.gguf']].filter(([n]) => n).map(([n, ext]) => `${n} ${ext}`).join(' · ');

/** "Find models on Hugging Face": the repositories with the tag strata or "strata" in the name (Control's `strata models search`). A list only: nothing is downloaded. */
export function HubModelSearch({ open, onClose, onUseFiles }: {
    open: boolean;
    onClose: () => void;
    onUseFiles?: (path?: string) => void;
}) {
    const [query, setQuery] = useState(''), [official, setOfficial] = useState(false);
    const [result, setResult] = useState<HubSearchResult | null>(null), [pending, setPending] = useState(false), [error, setError] = useState('');
    const [repo, setRepo] = useState<HubRepository | null>(null);
    async function search(words = query, own = official) {
        setPending(true);
        setError('');
        try {
            setResult(await api.get<HubSearchResult>(searchPath(words, own)));
        }
        catch (e) {
            setResult(null);
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            setPending(false);
        }
    }
    useEffect(() => {
        if (open && !result && !pending)
            void search();
    }, [open]);
    const rows = result?.repositories ?? [];
    const community = rows.some(r => !r.official);
    if (repo)
        return <RepoSizes open={open} repo={repo} onBack={() => setRepo(null)} onClose={onClose} onUseFiles={onUseFiles}/>;
    return <Dialog open={open} title={tr("Find models on Hugging Face")} className="hub-search-dialog" onClose={onClose} actions={<>{onUseFiles ? <Btn variant="ghost" size="sm" icon="folder" className="native-manage-import" onClick={() => onUseFiles()}>{tr("Use local model files (.strata or .gguf)…")}</Btn> : null}<Btn variant="primary" onClick={onClose}>{tr("Done")}</Btn></>}>
  <p className="small muted">{tr("Model repositories with the tag strata or strata in their name. Nothing is downloaded until you choose a size.")}</p>
  <form className="hub-search__form" onSubmit={e => { e.preventDefault(); if (!pending) void search(); }}>
   <input className="st-input" aria-label={tr("Words in the name")} placeholder={tr("Words in the name")} value={query} maxLength={200} spellCheck={false} disabled={pending} onChange={e => setQuery(e.target.value)}/>
   <Btn type="submit" icon="search" disabled={pending}>{tr("Search")}</Btn>
  </form>
  <label className="hub-search__own small"><input type="checkbox" checked={official} disabled={pending} onChange={e => { setOfficial(e.target.checked); void search(query, e.target.checked); }}/>{tr("Only Strata's own models")}</label>
  {community && !pending ? <p className="hub-search__note small" role="note"><Icon name="warning" size={16}/><span>{tr("Community repositories are other people's uploads: Strata has not checked what is in them.")}</span></p> : null}
  {result && result.complete === false ? <p className="hub-search__note small muted" role="note"><Icon name="info" size={16}/><span>{tr("There may be more further down the list: add a word to narrow it.")}</span></p> : null}
  <div className="hub-search__list" aria-busy={pending}>
   {pending ? <p className="small muted" role="status">{tr("Searching…")}</p> : rows.length ? <ul className="hub-search__rows">{rows.map(r => <li key={r.repo}>
     <div className="hub-search__name"><strong title={r.repo}>{r.repo}</strong><span className={`version-tag ${r.official ? 'hub-search__official' : 'version-tag--have'}`}>{tr(r.official ? 'Official' : 'Community')}</span></div>
     <p className="xs muted">{[fileCounts(r), r.architecture ?? '', tr("{0} downloads", [r.downloads.toLocaleString(localeTag())]), r.license ?? '', r.last_modified ? tr("Updated {0}", [r.last_modified]) : '', r.gated ? tr("Access on request") : ''].filter(Boolean).join(' · ')}</p>
     <span className="hub-search__row-actions"><Btn size="sm" variant="primary" icon="download" onClick={() => setRepo(r)}>{tr("Choose a size")}</Btn><Btn size="sm" variant="ghost" icon="link" disabled={!/^https:\/\//.test(r.url)} title={tr("Open page")} aria-label={tr("Open page")} onClick={() => void openExternal(r.url)}/></span>
    </li>)}</ul> : result ? <p className="small muted">{tr("No repository matched.")}</p> : null}
  </div>
  {result?.hidden_not_runnable && !pending ? <p className="xs muted">{tr("{0} more repositories are hidden: they hold a kind of model Strata does not run.", [String(result.hidden_not_runnable)])}</p> : null}
  {error ? <ErrorNotice message={error}/> : null}
 </Dialog>;
}

/** One repository: its sizes (each .gguf build, split parts together, and each .strata file) with the download size, one to pick, and its download
 * with progress. The files go into the app's models folder, in a folder of their own; when they are in, "Use this model" checks them the way
 * "Use local model files" does. */
function RepoSizes({ open, repo, onBack, onClose, onUseFiles }: {
    open: boolean;
    repo: HubRepository;
    onBack: () => void;
    onClose: () => void;
    onUseFiles?: (path?: string) => void;
}) {
    const [files, setFiles] = useState<HubFiles | null>(null), [pending, setPending] = useState(true), [error, setError] = useState('');
    const [picked, setPicked] = useState(''), [starting, setStarting] = useState(false), [queued, setQueued] = useState<{ id: string; first: string } | null>(null);
    const folder = useNative(s => s?.downloadDirectory) ?? '';
    const downloads = useDownloads();
    useEffect(() => {
        let live = true;
        setPending(true);
        api.get<HubFiles>(`/api/native/models/files?repo=${encodeURIComponent(repo.repo)}`)
            .then(next => { if (!live) return; setFiles(next); setPicked(next.sizes.find(s => s.offered)?.id ?? ''); })
            .catch(e => { if (live) setError(e instanceof Error ? e.message : String(e)); })
            .finally(() => { if (live) setPending(false); });
        return () => { live = false; };
    }, [repo.repo]);
    const size = files?.sizes.find(s => s.id === picked && s.offered);
    // Only the sizes Strata runs are listed: the others are counted, with the reason, in one line under the list.
    const shown = files ? files.sizes.filter(s => files.no_download || s.runs !== false && s.runs !== null) : [];
    const foreign = files && !files.no_download ? files.sizes.filter(s => s.runs === false) : [];
    const unread = files && !files.no_download ? files.sizes.filter(s => s.runs === null) : [];
    const kinds = [...new Set(foreign.map(s => s.architecture).filter(Boolean))].join(', ');
    const item: DownloadItem | undefined = queued ? downloads.items.find(i => i.id === queued.id) : undefined;
    async function download() {
        if (!files || !size)
            return;
        setStarting(true);
        setError('');
        try {
            const answer = await api.post<{ item: DownloadItem; first: string }>('/api/native/models/download', { repo: files.repo, revision: files.revision, choice: size.id });
            setQueued({ id: answer.item.id, first: answer.first });
            await refreshDownloads();
        }
        catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            setStarting(false);
        }
    }
    const act = (action: 'pause' | 'resume' | 'cancel') => { if (item) void downloadAction(action, item.id).catch(e => setError(e instanceof Error ? e.message : String(e))); };
    // The button that moves things on sits in the footer, where it is always in sight however long the list is.
    const action = files?.no_download === 'own' ? <Btn variant="primary" icon="models" onClick={onClose}>{tr("Show the model list")}</Btn>
        : item?.state === 'done' && onUseFiles && queued ? <Btn variant="primary" icon="models" onClick={() => onUseFiles(queued.first)}>{tr("Use this model")}</Btn>
            : files && !files.no_download && shown.some(s => s.offered) && !queued ? <Btn variant="primary" icon="download" disabled={!size || starting} onClick={() => void download()}>{size ? tr("Download {0} ({1})", [size.title, bytesLabel(size.bytes)]) : tr("Download")}</Btn>
                : null;
    return <Dialog open={open} title={tr("Find models on Hugging Face")} className="hub-search-dialog" onClose={onClose} actions={<>
   {folder && !queued && files && !files.no_download && shown.some(s => s.offered) ? <span className="xs muted hub-repo__folder" title={folder}>{tr("Saved in {0}", [folder])}</span> : null}
   <Btn variant={action ? 'ghost' : 'primary'} onClick={onClose}>{tr("Done")}</Btn>{action}
  </>}>
  <div className="hub-repo">
  <div className="hub-repo__head">
   <Btn size="sm" variant="ghost" icon="chevron" className="hub-repo__back" onClick={onBack}>{tr("Back to the list")}</Btn>
   <div className="hub-search__name"><strong title={repo.repo}>{repo.repo}</strong><span className={`version-tag ${repo.official ? 'hub-search__official' : 'version-tag--have'}`}>{tr(repo.official ? 'Official' : 'Community')}</span></div>
   <p className="xs muted">{[files?.license ?? repo.license ?? '', files ? tr("Version {0}", [files.revision.slice(0, 7)]) : ''].filter(Boolean).join(' · ')}</p>
  </div>
  {pending ? <p className="small muted" role="status">{tr("Reading the files of this repository…")}</p> : null}
  {files?.no_download === 'own' ? <div className="hub-search__note small" role="note"><Icon name="info" size={16}/><span>{tr("This is one of Strata's own models: choose it in the model list, where Strata downloads every part it needs.")}</span></div> : null}
  {files?.no_download === 'gated' ? <div className="hub-search__note small" role="note"><Icon name="warning" size={16}/><span>{tr("This repository needs an access request on huggingface.co, so Strata cannot download it.")}</span></div> : null}
  {files?.no_download === 'layout' ? <div className="hub-search__note small" role="note"><Icon name="warning" size={16}/><span>{tr("This model is made of more than .gguf and .strata files ({0}): Strata cannot tell which of them a size needs, so it does not download it from here.", [(files.other_files ?? []).slice(0, 3).join(', ')])}</span></div> : null}
  {files && files.sizes.length && !shown.length && foreign.length ? <div className="hub-search__note small" role="note"><Icon name="info" size={16}/><span>{tr("Strata does not run the kind of model in this repository ({0}).", [kinds])}</span></div> : null}
  {files && !files.sizes.length ? <p className="small muted">{tr("No .gguf or .strata model file is in this repository.")}</p> : null}
  {files && shown.length && !queued ? <div className="hub-sizes" role="radiogroup" aria-label={tr("Sizes")}>{shown.map(s => {
            const can = s.offered && !queued;
            return <button key={s.id} type="button" role="radio" aria-checked={picked === s.id} disabled={!can} className="hub-size" data-picked={picked === s.id || undefined} onClick={() => setPicked(s.id)}>
       <span className="hub-size__dot" aria-hidden="true"/>
       <span className="hub-size__main"><strong>{s.title}</strong><small className="muted">{s.parts > 1 ? tr("{0} files", [String(s.parts)]) : s.name}</small>{(s.with ?? []).map(w => <small key={w.id} className="muted">{tr("+ per-layer embeddings ({0}, {1})", [w.name, bytesLabel(w.bytes)])}</small>)}{!s.offered && s.why && !files.no_download ? <small className="muted">{s.why === 'parts' ? tr("{0} of its {1} files are not in the repository.", [String(s.missing), String(s.parts)]) : tr("Hugging Face publishes no SHA-256 for this file, so Strata could not check it.")}</small> : null}</span>
       <span className="hub-size__bytes">{bytesLabel(s.bytes)}</span>
      </button>;
        })}</div> : null}
  {foreign.length && shown.length && !queued ? <p className="xs muted">{tr("{0} sizes are hidden: Strata does not run their kind of model ({1}).", [String(foreign.length), kinds])}</p> : null}
  {unread.length && !queued ? <p className="xs muted">{tr("{0} sizes are hidden: their files could not be read, so Strata cannot tell what model they are.", [String(unread.length)])}</p> : null}
  {files && !files.complete ? <p className="small muted">{tr("The repository has more files than were read: some sizes may be missing.")}</p> : null}
  {files?.picture_readers.length && !files.no_download && !queued ? <p className="xs muted">{tr("This downloads the text model. Its picture reader ({0}) is not included.", [files.picture_readers.map(f => f.name).join(', ')])}</p> : null}
  {files?.draft_layers?.length && !files.no_download && !queued ? <p className="xs muted">{tr("Its draft layer ({0}) is not included.", [files.draft_layers.map(f => f.name).join(', ')])}</p> : null}
  {files?.loop_files?.length && !files.no_download && !queued ? <p className="xs muted">{tr("Its Loop file ({0}) is not included.", [files.loop_files.map(f => f.name).join(', ')])}</p> : null}
  {item ? <ul className="dl-rows hub-repo__download"><DownloadRow item={item} onAction={act}/></ul> : queued ? <p className="small muted" role="status">{tr("Starting the download…")}</p> : null}
  {item?.state === 'done' ? <div className="hub-search__note small" role="status"><Icon name="check" size={16}/><span>{tr("Downloaded. Strata checks the files before it loads them.")}</span></div> : null}
  {!repo.official && files && !files.no_download && !queued ? <p className="xs muted">{tr("Strata checks that each file is the one the repository publishes (its SHA-256). It has not checked what the files are: they are somebody else's upload.")}</p> : null}
  {error ? <ErrorNotice message={error}/> : null}
 </div>
 </Dialog>;
}
