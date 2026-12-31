import { useEffect, useMemo, useState } from "react"
import {
  cancelCrossVideoSearch,
  createCrossVideoSearch,
  getCrossVideoCandidateDetail,
  getCrossVideoIndexStatus,
  getCrossVideoSearch,
  getCrossVideoSearchResults,
  listCrossVideoTargets,
  mediaUrl,
  rebuildCrossVideoIndex,
  reviewCrossVideoCandidate,
  type CrossVideoCandidate,
  type CrossVideoIndexStatus,
  type CrossVideoSearchResults,
  type CrossVideoSearchStatus,
  type CrossVideoTarget,
} from "../api"

const pane = "rounded-xl border border-edge bg-panel"
const badge = "inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs font-semibold"
const mono = "font-mono tabular-nums"
const btn = "inline-flex min-h-10 items-center justify-center gap-2 rounded-lg border border-edge px-3 text-sm text-slate-100 hover:bg-white/5 disabled:cursor-not-allowed disabled:opacity-55"
const primary = "inline-flex min-h-10 items-center justify-center gap-2 rounded-lg bg-signal px-3 text-sm font-semibold text-slate-950 hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-55"

const pad = (n: number) => String(Math.max(0, Math.floor(n))).padStart(2, "0")
const formatClock = (v: number) => `${pad(Math.floor(v / 3600))}:${pad(Math.floor(v / 60) % 60)}:${pad(Math.floor(v) % 60)}`
const pct = (v?: number | null) => (typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : "—")

function methodLabel(method: string): string {
  const map: Record<string, string> = { face: "Face", hybrid: "Hybrid", body: "Body", face_body_conflict: "Conflict", insufficient_evidence: "Insufficient" }
  return map[method] ?? method
}
function methodCls(method: string): string {
  if (method === "face") return "bg-sky-400/10 text-sky-300"
  if (method === "hybrid") return "bg-emerald-400/10 text-emerald-300"
  if (method === "body") return "bg-amber-400/10 text-amber-300"
  return "bg-slate-700/40 text-slate-200"
}
function reviewCls(s: string): string {
  if (s === "confirmed") return "bg-emerald-400/10 text-emerald-300"
  if (s === "rejected") return "bg-rose-400/10 text-rose-300"
  return "bg-slate-700/40 text-slate-300"
}

function Crop({ src, label, className = "" }: { src: string; label: string; className?: string }) {
  return (
    <div className={`relative grid place-items-center overflow-hidden rounded-lg border border-edge bg-thumb ${className}`}>
      {src ? <img src={mediaUrl(src)} alt={label} className="size-full object-cover" onError={e => { e.currentTarget.style.display = "none" }} /> : <span className="text-[11px] text-muted">No crop</span>}
    </div>
  )
}

export function CrossVideoSearchPanel({
  initialSourceIdentityId,
  onOpenAppearance,
}: {
  initialSourceIdentityId?: number | null
  onOpenAppearance: (videoId: string, sec: number) => void
}) {
  const [targets, setTargets] = useState<CrossVideoTarget[]>([])
  const [targetsLoading, setTargetsLoading] = useState(false)
  const [indexStatus, setIndexStatus] = useState<CrossVideoIndexStatus | null>(null)
  const [sourceId, setSourceId] = useState<number | "">("")
  const [excludeSource, setExcludeSource] = useState(true)
  const [topK, setTopK] = useState(10)
  const [minConfidence, setMinConfidence] = useState(0.7)
  const [videoFilter, setVideoFilter] = useState<string[]>([])
  const [search, setSearch] = useState<CrossVideoSearchStatus | null>(null)
  const [results, setResults] = useState<CrossVideoSearchResults | null>(null)
  const [selectedCandidateId, setSelectedCandidateId] = useState<number | null>(null)
  const [detail, setDetail] = useState<any | null>(null)
  const [busy, setBusy] = useState("")
  const [error, setError] = useState("")
  const [includeRejected, setIncludeRejected] = useState(false)

  const source = useMemo(() => targets.find(t => t.identity_id === Number(sourceId)) ?? null, [targets, sourceId])
  const availableVideos = useMemo(() => {
    const m = new Map<string, string>()
    for (const t of targets) m.set(t.video_id, t.video_original_name)
    return Array.from(m.entries()).map(([video_id, name]) => ({ video_id, name }))
  }, [targets])

  const loadTargets = async () => {
    setTargetsLoading(true)
    setError("")
    try {
      const [t, idx] = await Promise.all([listCrossVideoTargets(), getCrossVideoIndexStatus()])
      setTargets(t)
      setIndexStatus(idx)
      if (initialSourceIdentityId && t.some(x => x.identity_id === initialSourceIdentityId)) setSourceId(initialSourceIdentityId)
      else if (!sourceId && t.length > 0) setSourceId(t[0].identity_id)
    } catch (e: any) {
      setError(e?.message || "Failed to load cross-video targets")
    } finally {
      setTargetsLoading(false)
    }
  }

  useEffect(() => { void loadTargets() }, []) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (initialSourceIdentityId && targets.some(t => t.identity_id === initialSourceIdentityId)) setSourceId(initialSourceIdentityId)
  }, [initialSourceIdentityId, targets])

  useEffect(() => {
    if (!search) return
    if (!["queued", "running", "cancelling"].includes(search.status)) return
    const id = search.search_id
    const timer = window.setInterval(async () => {
      try {
        const s = await getCrossVideoSearch(id)
        setSearch(s)
        if (!["queued", "running", "cancelling"].includes(s.status)) {
          const r = await getCrossVideoSearchResults(id, { limit: 100, include_rejected: false })
          setResults(r)
          setIncludeRejected(false)
        }
      } catch { /* ignore polling errors */ }
    }, 1500)
    return () => window.clearInterval(timer)
  }, [search?.search_id, search?.status]) // eslint-disable-line react-hooks/exhaustive-deps

  const runSearch = async () => {
    if (!sourceId) return
    setBusy("search")
    setError("")
    setResults(null)
    setDetail(null)
    setSelectedCandidateId(null)
    try {
      const s = await createCrossVideoSearch({
        source_identity_id: Number(sourceId),
        top_k: topK,
        min_confidence: minConfidence,
        exclude_source_video: excludeSource,
        video_ids: videoFilter,
      })
      setSearch(s)
    } catch (e: any) {
      setError(e?.message || "Failed to start cross-video search")
    } finally {
      setBusy("")
    }
  }

  const refreshResults = async (nextIncludeRejected = includeRejected) => {
    if (!search) return
    try {
      const r = await getCrossVideoSearchResults(search.search_id, { limit: 100, include_rejected: nextIncludeRejected })
      setResults(r)
    } catch (e: any) {
      setError(e?.message || "Failed to load results")
    }
  }

  const openDetail = async (candidateId: number) => {
    setSelectedCandidateId(candidateId)
    try {
      setDetail(await getCrossVideoCandidateDetail(candidateId))
    } catch (e: any) {
      setError(e?.message || "Failed to load candidate detail")
    }
  }

  const doReview = async (candidateId: number, review_status: "confirmed" | "rejected" | "unreviewed") => {
    try {
      await reviewCrossVideoCandidate(candidateId, { review_status })
      await refreshResults()
      if (selectedCandidateId === candidateId) await openDetail(candidateId)
    } catch (e: any) {
      setError(e?.message || "Failed to save review")
    }
  }

  const doRebuild = async () => {
    setBusy("rebuild")
    setError("")
    try {
      await rebuildCrossVideoIndex()
      setIndexStatus(await getCrossVideoIndexStatus())
    } catch (e: any) {
      setError(e?.message || "Failed to rebuild cross-video index")
    } finally {
      setBusy("")
    }
  }

  const doCancel = async () => {
    if (!search) return
    try { setSearch(await cancelCrossVideoSearch(search.search_id)) } catch (e: any) { setError(e?.message || "Failed to cancel search") }
  }

  const selectedCandidate = results?.candidates.find(c => c.candidate_id === selectedCandidateId) ?? null

  return (
    <div className="space-y-5">
      <div className={`${pane} p-4 sm:p-5`}>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold">Cross-Video Person Search</h2>
            <p className="mt-1 text-sm text-muted">Separate candidate-discovery layer. Results are not auto-merged identities. Same-video identities remain Stage 2.</p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" className={btn} onClick={() => void loadTargets()} disabled={targetsLoading}>{targetsLoading ? "Loading…" : "Refresh"}</button>
            <button type="button" className={btn} onClick={() => void doRebuild()} disabled={busy === "rebuild" || !!indexStatus?.rebuild_in_progress}>{busy === "rebuild" ? "Rebuilding…" : "Rebuild index"}</button>
          </div>
        </div>
        {error && <p className="mt-3 rounded-lg border border-red-400/30 bg-red-400/10 px-3 py-2 text-sm text-red-200">{error}</p>}
        <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
          <div className="space-y-3">
            <label className="grid gap-1.5 text-sm text-muted">Source identity
              <select className="min-h-11 rounded-lg border border-edge bg-canvas px-3 text-slate-100" value={sourceId} onChange={e => setSourceId(e.target.value ? Number(e.target.value) : "")}> 
                <option value="">Select identity…</option>
                {targets.map(t => <option key={t.identity_id} value={t.identity_id}>{t.video_original_name} · {t.label} ({t.identity_source}, {t.appearance_count} app.)</option>)}
              </select>
            </label>
            {source && (
              <div className="flex gap-3 rounded-lg border border-edge bg-canvas/50 p-3">
                <Crop src={source.best_face_crop_url || source.best_body_crop_url} label={source.label} className="h-24 w-20 shrink-0" />
                <div className="min-w-0 text-sm">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-semibold text-slate-100">{source.label}</span>
                    <span className={`${badge} ${methodCls(source.identity_source)}`}>{source.identity_source}</span>
                    <span className={`${badge} bg-slate-700/40 text-slate-200 ${mono}`}>{source.identity_key}</span>
                  </div>
                  <p className="mt-1 text-muted">{source.video_original_name}</p>
                  <p className="mt-1 text-muted">Embeddings: face {source.face_embedding_available ? "yes" : "no"} · body {source.body_embedding_available ? "yes" : "no"}</p>
                </div>
              </div>
            )}
            <div className="grid gap-3 sm:grid-cols-3">
              <label className="grid gap-1.5 text-sm text-muted">Top K<input type="number" min={1} max={50} className="min-h-11 rounded-lg border border-edge bg-canvas px-3 text-slate-100" value={topK} onChange={e => setTopK(Math.max(1, Math.min(50, Number(e.target.value) || 10)))} /></label>
              <label className="grid gap-1.5 text-sm text-muted">Min confidence<input type="number" min={0} max={1} step={0.01} className="min-h-11 rounded-lg border border-edge bg-canvas px-3 text-slate-100" value={minConfidence} onChange={e => setMinConfidence(Math.max(0, Math.min(1, Number(e.target.value) || 0)))} /></label>
              <label className="flex items-center gap-2 self-end rounded-lg border border-edge bg-canvas/40 px-3 py-2 text-sm text-slate-200"><input type="checkbox" checked={excludeSource} onChange={e => setExcludeSource(e.target.checked)} />Exclude source video</label>
            </div>
            <div>
              <p className="mb-1.5 text-sm text-muted">Target videos (empty = all indexed/completed videos)</p>
              <div className="flex max-h-32 flex-wrap gap-2 overflow-auto rounded-lg border border-edge bg-canvas/30 p-2">
                {availableVideos.length === 0 && <span className="text-sm text-muted">No videos with identity profiles.</span>}
                {availableVideos.map(v => {
                  const checked = videoFilter.includes(v.video_id)
                  return (
                    <label key={v.video_id} className={`inline-flex items-center gap-2 rounded-md border px-2 py-1 text-xs ${checked ? "border-cyan-400/40 bg-cyan-400/10 text-signal" : "border-edge text-muted"}`}>
                      <input type="checkbox" checked={checked} onChange={e => setVideoFilter(cur => e.target.checked ? [...cur, v.video_id] : cur.filter(x => x !== v.video_id))} />
                      <span className="max-w-56 truncate">{v.name}</span>
                    </label>
                  )
                })}
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              <button type="button" className={primary} onClick={() => void runSearch()} disabled={!sourceId || busy === "search"}>{busy === "search" ? "Starting…" : "Find likely matches"}</button>
              {search && ["queued", "running", "cancelling"].includes(search.status) && <button type="button" className={btn} onClick={() => void doCancel()}>Cancel</button>}
            </div>
          </div>
          <div className="space-y-3">
            <div className="rounded-lg border border-edge bg-canvas/40 p-3 text-sm">
              <div className="flex items-center justify-between gap-2"><span className="font-medium text-slate-100">Index status</span>{indexStatus && <span className={`${badge} ${indexStatus.is_synced ? "bg-emerald-400/10 text-emerald-300" : "bg-amber-400/10 text-amber-300"}`}>{indexStatus.is_synced ? "Synced" : "Dirty"}</span>}</div>
              {indexStatus ? (
                <div className="mt-2 grid grid-cols-2 gap-2 text-muted">
                  <div>Profiles: <span className={`${mono} text-slate-200`}>{indexStatus.indexed_profile_count}</span></div>
                  <div>Videos: <span className={`${mono} text-slate-200`}>{indexStatus.indexed_video_count}</span></div>
                  <div>Face vecs: <span className={`${mono} text-slate-200`}>{indexStatus.face_vectors}</span></div>
                  <div>Body vecs: <span className={`${mono} text-slate-200`}>{indexStatus.body_vectors}</span></div>
                  <div>Dirty videos: <span className={`${mono} text-slate-200`}>{indexStatus.dirty_video_count}</span></div>
                  <div>Generation: <span className={`${mono} text-slate-200`}>{indexStatus.generation_id.slice(0, 8) || "—"}</span></div>
                </div>
              ) : <p className="mt-2 text-muted">No index status.</p>}
            </div>
            {search && (
              <div className="rounded-lg border border-edge bg-canvas/40 p-3 text-sm">
                <div className="flex items-center justify-between gap-2"><span className="font-medium text-slate-100">Search #{search.search_id}</span><span className={`${badge} ${search.status === "completed" ? "bg-emerald-400/10 text-emerald-300" : search.status === "failed" ? "bg-rose-400/10 text-rose-300" : "bg-cyan-400/10 text-signal"}`}>{search.status}</span></div>
                <p className="mt-1 text-muted">{search.stage} · {search.progress_pct.toFixed(0)}% · {search.processed_videos}/{search.total_videos} videos</p>
                <div className="mt-2 h-2 rounded-full bg-edge"><div className="h-full rounded-full bg-signal transition-all" style={{ width: `${Math.max(0, Math.min(100, search.progress_pct))}%` }} /></div>
                <div className="mt-2 grid grid-cols-2 gap-2 text-muted">
                  <div>Candidates: <span className={`${mono} text-slate-200`}>{search.candidate_count}</span></div>
                  <div>Rejected: <span className={`${mono} text-slate-200`}>{search.rejected_count}</span></div>
                  <div>Ambiguous: <span className={`${mono} text-slate-200`}>{search.ambiguous_rejected_count}</span></div>
                  <div>Compared: <span className={`${mono} text-slate-200`}>{search.compared_count}</span></div>
                </div>
                {search.error_message && <p className="mt-2 text-rose-200">{search.error_message}</p>}
                {search.video_availability?.length > 0 && <p className="mt-2 text-xs text-muted">Targets: {search.video_availability.map(v => `${v.original_name || v.video_id.slice(0, 8)}=${v.status}`).join(", ")}</p>}
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,0.9fr)]">
        <section className={`${pane} p-4 sm:p-5`} aria-label="Cross-video candidates">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-semibold">Candidates {results ? <span className="text-muted">({results.total})</span> : null}</h3>
            <div className="flex items-center gap-2">
              <label className="inline-flex items-center gap-2 text-sm text-muted"><input type="checkbox" checked={includeRejected} onChange={e => { setIncludeRejected(e.target.checked); void refreshResults(e.target.checked) }} />Show reviewed/rejected</label>
              <button type="button" className={btn} onClick={() => void refreshResults()} disabled={!search}>Refresh</button>
            </div>
          </div>
          {!results && <p className="text-muted">Run a search to see candidate matches.</p>}
          {results && results.candidates.length === 0 && <p className="text-muted">No candidates above the current threshold.</p>}
          <div className="space-y-3">
            {results?.candidates.map(c => (
              <article key={c.candidate_id} className={`rounded-lg border p-3 ${selectedCandidateId === c.candidate_id ? "border-cyan-400/40 bg-cyan-400/5" : "border-edge bg-canvas/40"}`}>
                <div className="flex gap-3">
                  <Crop src={c.best_face_crop_url || c.best_body_crop_url} label={c.label} className="h-24 w-20 shrink-0" />
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <button type="button" className="font-semibold text-slate-100 hover:text-signal" onClick={() => void openDetail(c.candidate_id)}>{c.label}</button>
                      <span className={`${badge} ${methodCls(c.method)}`}>{methodLabel(c.method)}</span>
                      <span className={`${badge} bg-emerald-400/10 text-emerald-300 ${mono}`}>{pct(c.internal_confidence)}</span>
                      <span className={`${badge} ${reviewCls(c.review_status)}`}>{c.review_status}</span>
                    </div>
                    <p className="mt-1 truncate text-sm text-muted">{c.video_original_name} · <span className={mono}>{c.identity_key}</span></p>
                    <p className="mt-1 text-sm text-muted">Face {pct(c.face_similarity)} · Body {pct(c.body_similarity)} · {c.appearance_count} appearances · {formatClock(c.first_seen_sec)}–{formatClock(c.last_seen_sec)}</p>
                    <p className="mt-1 line-clamp-2 text-xs text-slate-300">{c.explanation || c.reason}</p>
                    <div className="mt-2 flex flex-wrap gap-2">
                      <button type="button" className={btn} onClick={() => onOpenAppearance(c.video_id, c.first_seen_sec)}>Open video</button>
                      <button type="button" className={btn} onClick={() => void openDetail(c.candidate_id)}>Details</button>
                      <button type="button" className={btn} onClick={() => void doReview(c.candidate_id, "confirmed")}>Confirm</button>
                      <button type="button" className={btn} onClick={() => void doReview(c.candidate_id, "rejected")}>Reject</button>
                    </div>
                  </div>
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className={`${pane} p-4 sm:p-5`} aria-label="Candidate detail">
          <h3 className="mb-3 font-semibold">Candidate detail</h3>
          {!selectedCandidate && <p className="text-muted">Select a candidate to inspect evidence.</p>}
          {selectedCandidate && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <p className="mb-1 text-xs text-muted">Source</p>
                  <Crop src={String(detail?.source?.best_face_crop_url || detail?.source?.best_body_crop_url || source?.best_face_crop_url || "")} label="Source" className="aspect-[4/5] w-full" />
                  <p className="mt-1 text-sm text-slate-100">{String(detail?.source?.label || source?.label || "Source")}</p>
                  <p className="text-xs text-muted">{String(detail?.source?.video_original_name || source?.video_original_name || "")}</p>
                </div>
                <div>
                  <p className="mb-1 text-xs text-muted">Target</p>
                  <Crop src={selectedCandidate.best_face_crop_url || selectedCandidate.best_body_crop_url} label="Target" className="aspect-[4/5] w-full" />
                  <p className="mt-1 text-sm text-slate-100">{selectedCandidate.label}</p>
                  <p className="text-xs text-muted">{selectedCandidate.video_original_name}</p>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2 text-sm">
                <div className="rounded-lg border border-edge bg-canvas/40 p-2"><p className="text-muted">Confidence</p><p className={`${mono} text-slate-100`}>{pct(selectedCandidate.internal_confidence)}</p></div>
                <div className="rounded-lg border border-edge bg-canvas/40 p-2"><p className="text-muted">Method</p><p className="text-slate-100">{methodLabel(selectedCandidate.method)}</p></div>
                <div className="rounded-lg border border-edge bg-canvas/40 p-2"><p className="text-muted">Face</p><p className={`${mono} text-slate-100`}>{pct(selectedCandidate.face_similarity)} (max {pct(selectedCandidate.face_max_similarity)})</p></div>
                <div className="rounded-lg border border-edge bg-canvas/40 p-2"><p className="text-muted">Body</p><p className={`${mono} text-slate-100`}>{pct(selectedCandidate.body_similarity)}</p></div>
              </div>
              <div>
                <p className="text-xs text-muted">Reason / explanation</p>
                <p className="mt-1 text-sm text-slate-200">{selectedCandidate.explanation || selectedCandidate.reason}</p>
              </div>
              <div>
                <p className="text-xs text-muted">Diagnostics</p>
                <div className="mt-1 flex flex-wrap gap-1.5">
                  <span className={`${badge} bg-slate-700/40 text-slate-200`}>face pairs {selectedCandidate.supporting_face_pairs}</span>
                  <span className={`${badge} bg-slate-700/40 text-slate-200`}>face protos {selectedCandidate.face_prototypes_used}</span>
                  <span className={`${badge} bg-slate-700/40 text-slate-200`}>retrieval {selectedCandidate.retrieval_sources || "scan"}</span>
                </div>
                {selectedCandidate.warnings?.length > 0 && <div className="mt-2 flex flex-wrap gap-1.5">{selectedCandidate.warnings.map((w, i) => <span key={i} className={`${badge} bg-amber-400/10 text-amber-300`}>{w}</span>)}</div>}
              </div>
              <div className="flex flex-wrap gap-2">
                <button type="button" className={btn} onClick={() => onOpenAppearance(selectedCandidate.video_id, selectedCandidate.first_seen_sec)}>Open target video</button>
                <button type="button" className={btn} onClick={() => void doReview(selectedCandidate.candidate_id, "confirmed")}>Confirm</button>
                <button type="button" className={btn} onClick={() => void doReview(selectedCandidate.candidate_id, "rejected")}>Reject</button>
                <button type="button" className={btn} onClick={() => void doReview(selectedCandidate.candidate_id, "unreviewed")}>Reset</button>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
