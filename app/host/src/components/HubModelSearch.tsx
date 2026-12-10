import { localeTag, tr } from '../lib/i18n';
import { useEffect, useState } from 'react';
import { Btn, Dialog, ErrorNotice, Icon } from './ui';
import { api } from '../lib/client';
import { openExternal } from '../lib/open-external';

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
}
export interface HubSearchResult {
    source: string;
    repositories: HubRepository[];
    more: number;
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

/** "12 .strata · 1 .gguf": file types, the same in every language. */
export const fileCounts = (r: HubRepository) => r.strata_files === null ? '' : [[r.strata_files, '.strata'], [r.gguf_files ?? 0, '.gguf']].filter(([n]) => n).map(([n, ext]) => `${n} ${ext}`).join(' · ');

/** "Find models on Hugging Face": the repositories with the tag strata or "strata" in the name (Control's `strata models search`). A list only: nothing is downloaded. */
export function HubModelSearch({ open, onClose, onUseFiles }: {
    open: boolean;
    onClose: () => void;
    onUseFiles?: () => void;
}) {
    const [query, setQuery] = useState(''), [official, setOfficial] = useState(false);
    const [result, setResult] = useState<HubSearchResult | null>(null), [pending, setPending] = useState(false), [error, setError] = useState('');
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
    return <Dialog open={open} title={tr("Find models on Hugging Face")} className="hub-search-dialog" onClose={onClose} actions={<>{onUseFiles ? <Btn variant="ghost" size="sm" icon="folder" className="native-manage-import" onClick={onUseFiles}>{tr("Use local model files (.strata or .gguf)…")}</Btn> : null}<Btn variant="primary" onClick={onClose}>{tr("Done")}</Btn></>}>
  <p className="small muted">{tr("Model repositories with the tag strata or strata in their name. Nothing is downloaded.")}</p>
  <form className="hub-search__form" onSubmit={e => { e.preventDefault(); if (!pending) void search(); }}>
   <input className="st-input" aria-label={tr("Words in the name")} placeholder={tr("Words in the name")} value={query} maxLength={200} spellCheck={false} disabled={pending} onChange={e => setQuery(e.target.value)}/>
   <Btn type="submit" icon="search" disabled={pending}>{tr("Search")}</Btn>
  </form>
  <label className="hub-search__own small"><input type="checkbox" checked={official} disabled={pending} onChange={e => { setOfficial(e.target.checked); void search(query, e.target.checked); }}/>{tr("Only Strata's own models")}</label>
  {community && !pending ? <p className="hub-search__note small" role="note"><Icon name="warning" size={16}/><span>{tr("Community repositories are other people's uploads: Strata has not checked their files. Download the files yourself, then check them with Use local model files.")}</span></p> : null}
  {result && result.complete === false ? <p className="hub-search__note small muted" role="note"><Icon name="info" size={16}/><span>{tr("There may be more further down the list: add a word to narrow it.")}</span></p> : null}
  <div className="hub-search__list" aria-busy={pending}>
   {pending ? <p className="small muted" role="status">{tr("Searching…")}</p> : rows.length ? <ul className="hub-search__rows">{rows.map(r => <li key={r.repo}>
     <div className="hub-search__name"><strong title={r.repo}>{r.repo}</strong><span className={`version-tag ${r.official ? 'hub-search__official' : 'version-tag--have'}`}>{tr(r.official ? 'Official' : 'Community')}</span></div>
     <p className="xs muted">{[fileCounts(r), tr("{0} downloads", [r.downloads.toLocaleString(localeTag())]), r.license ?? '', r.last_modified ? tr("Updated {0}", [r.last_modified]) : '', r.gated ? tr("Access on request") : ''].filter(Boolean).join(' · ')}</p>
     <Btn size="sm" icon="link" disabled={!/^https:\/\//.test(r.url)} onClick={() => void openExternal(r.url)}>{tr("Open page")}</Btn>
    </li>)}</ul> : result ? <p className="small muted">{tr("No repository matched.")}</p> : null}
  </div>
  {error ? <ErrorNotice message={error}/> : null}
 </Dialog>;
}
