import { useCallback, useEffect, useState } from "react"
import {
  buildIdentities,
  getIdentities,
  getIdentityDetail,
  mediaUrl,
  type IdentityDetail,
  type IdentityProfile,
} from "../api"

const pane = "rounded-xl border border-edge bg-panel"
const badge = "inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs font-semibold"
const mono = "font-mono tabular-nums"

const pad = (n: number) => String(Math.max(0, Math.floor(n))).padStart(2, "0")
const formatClock = (v: number) =>
  `${pad(Math.floor(v / 3600))}:${pad(Math.floor(v / 60) % 60)}:${pad(Math.floor(v) % 60)}`
const formatDwell = (v: number) => `${pad(Math.floor(v / 60))}m ${pad(Math.floor(v) % 60)}s`

function sourceBadge(source: string): { label: string; cls: string } {
  if (source === "face") return { label: "Face", cls: "bg-sky-400/10 text-sky-300" }
  if (source === "hybrid") return { label: "Hybrid", cls: "bg-emerald-400/10 text-emerald-300" }
  return { label: "Body fallback", cls: "bg-amber-400/10 text-amber-300" }
}

function methodLabel(method: string): string {
  const map: Record<string, string> = {
    new_profile: "New identity",
    face: "Face match",
    hybrid: "Face + body match",
    body: "Body fallback",
  }
  return map[method] ?? method
}

function CropBox({ src, alt, className = "" }: { src: string; alt: string; className?: string }) {
  return (
    <div className={`relative grid shrink-0 place-items-center overflow-hidden rounded-lg border border-edge bg-thumb ${className}`}>
      {src ? (
        <img
          src={mediaUrl(src)}
          alt={alt}
          className="size-full object-cover"
          onError={e => {
            e.currentTarget.style.display = "none"
          }}
        />
      ) : (
        <span className="text-xs text-muted">No face crop</span>
      )}
    </div>
  )
}

export function IdentitiesPanel({
  videoId,
  jobStatus,
  onJumpToTime,
  onCrossVideoSearch,
}: {
  videoId: string
  jobStatus?: string
  onJumpToTime: (sec: number) => void
  onCrossVideoSearch?: (identityId: number) => void
}) {
  const [identities, setIdentities] = useState<IdentityProfile[]>([])
  const [loading, setLoading] = useState(false)
  const [building, setBuilding] = useState(false)
  const [error, setError] = useState("")
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [detail, setDetail] = useState<IdentityDetail | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)

  const loadList = useCallback(
    (signal?: AbortSignal) => {
      if (!videoId) return Promise.resolve()
      setLoading(true)
      setError("")
      return getIdentities(videoId, signal)
        .then(list => {
          if (signal?.aborted) return
          const rows = Array.isArray(list) ? list : []
          setIdentities(rows)
          setSelectedId(prev => (prev && rows.some(r => r.id === prev) ? prev : (rows[0]?.id ?? null)))
        })
        .catch(err => {
          if (signal?.aborted || (err instanceof DOMException && err.name === "AbortError")) return
          setError(err instanceof Error ? err.message : "Could not load identities")
        })
        .finally(() => {
          if (!signal?.aborted) setLoading(false)
        })
    },
    [videoId],
  )

  useEffect(() => {
    setIdentities([])
    setSelectedId(null)
    setDetail(null)
    setError("")
    if (!videoId || jobStatus !== "completed") return
    const controller = new AbortController()
    void loadList(controller.signal)
    return () => controller.abort()
  }, [videoId, jobStatus, loadList])

  useEffect(() => {
    setDetail(null)
    if (!videoId || selectedId === null) return
    const controller = new AbortController()
    setDetailLoading(true)
    getIdentityDetail(videoId, selectedId, controller.signal)
      .then(d => {
        if (!controller.signal.aborted && d.video_id === videoId) setDetail(d)
      })
      .catch(err => {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) return
        setError(err instanceof Error ? err.message : "Could not load identity details")
      })
      .finally(() => {
        if (!controller.signal.aborted) setDetailLoading(false)
      })
    return () => controller.abort()
  }, [videoId, selectedId])

  function handleBuild() {
    if (!videoId || building) return
    setBuilding(true)
    setError("")
    buildIdentities(videoId)
      .then(list => {
        const rows = Array.isArray(list) ? list : []
        setIdentities(rows)
        setSelectedId(rows[0]?.id ?? null)
        setDetail(null)
      })
      .catch(err => setError(err instanceof Error ? err.message : "Could not build identities"))
      .finally(() => setBuilding(false))
  }

  if (!videoId) {
    return <p className={`${pane} p-5 text-muted`}>Select a video to view persistent identities.</p>
  }
  if (jobStatus && jobStatus !== "completed") {
    return (
      <p className={`${pane} p-5 text-muted`}>
        Identities are available once video indexing completes (current status: {jobStatus}).
      </p>
    )
  }

  const activeDetail = detail && detail.video_id === videoId ? detail : null

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold">Persistent Identities</h2>
          <p className="text-sm text-muted">
            Face (YuNet + SFace) and body Re-ID profiles within this video only. Profiles fuse fragmented tracks when evidence supports the same person.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={loading || building}
            onClick={() => void loadList()}
            className="min-h-11 rounded-lg border border-edge px-4 text-sm font-medium text-slate-100 hover:bg-white/8 disabled:opacity-50"
          >
            Refresh
          </button>
          <button
            type="button"
            disabled={loading || building}
            onClick={handleBuild}
            className="min-h-11 rounded-lg border border-cyan-400/35 bg-cyan-400/10 px-4 text-sm font-medium text-signal hover:bg-cyan-400/18 disabled:opacity-50"
          >
            {building ? "Building identities…" : "Build / Rebuild Identities"}
          </button>
        </div>
      </div>

      {error && (
        <p role="alert" className="rounded-lg border border-rose-400/30 bg-rose-400/10 p-3 text-sm text-rose-100">
          {error}
        </p>
      )}

      {loading && !identities.length ? (
        <p className={`${pane} p-5 text-muted`}>Loading identities…</p>
      ) : !identities.length ? (
        <div className={`${pane} p-5 text-muted`}>
          <p className="font-medium text-slate-200">No identity profiles stored for this video yet.</p>
          <p className="mt-1 text-sm">
            Newly indexed videos build identities automatically. For videos processed earlier, click{" "}
            <span className="text-signal">Build / Rebuild Identities</span> to create profiles from the stored visits (no full video re-tracking needed).
          </p>
        </div>
      ) : (
        <>
          <p className="text-sm text-muted">
            <span className={mono}>{identities.length}</span> persistent {identities.length === 1 ? "identity" : "identities"} in this video
          </p>
          <div className="grid items-stretch gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {identities.map(item => {
              const src = sourceBadge(item.identity_source)
              const selected = item.id === selectedId
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setSelectedId(item.id)}
                  aria-pressed={selected}
                  className={`${pane} p-3 text-left transition hover:border-cyan-400/35 ${selected ? "border-cyan-400/50 ring-1 ring-cyan-400/30" : ""}`}
                >
                  <CropBox src={item.best_face_crop_url || item.best_body_crop_url} alt={item.label} className="mx-auto h-36 w-28" />
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-slate-100">{item.label}</span>
                    <span className={`${badge} ${src.cls}`}>{src.label}</span>
                  </div>
                  <dl className="mt-3 grid grid-cols-2 gap-2 border-t border-edge pt-3 text-xs text-muted">
                    <div>
                      <dt>Appearances</dt>
                      <dd className={`${mono} mt-0.5 text-slate-100`}>{item.appearance_count}</dd>
                    </div>
                    <div>
                      <dt>Confidence</dt>
                      <dd className={`${mono} mt-0.5 text-slate-100`}>{Math.round(item.identity_confidence * 100)}%</dd>
                    </div>
                    <div>
                      <dt>First seen</dt>
                      <dd className={`${mono} mt-0.5 text-slate-100`}>{formatClock(item.first_seen_sec)}</dd>
                    </div>
                    <div>
                      <dt>Total dwell</dt>
                      <dd className={`${mono} mt-0.5 text-slate-100`}>{formatDwell(item.total_dwell_sec)}</dd>
                    </div>
                  </dl>
                  <div className="mt-2 flex flex-wrap gap-1">
                    {item.track_ids.slice(0, 5).map(t => (
                      <span key={t} className={`${badge} bg-slate-700/40 text-slate-200 ${mono}`}>#{t}</span>
                    ))}
                    {item.track_ids.length > 5 && (
                      <span className="text-xs text-muted">+{item.track_ids.length - 5} more</span>
                    )}
                  </div>
                </button>
              )
            })}
          </div>

          {selectedId !== null && (
            <section className={`${pane} p-4 sm:p-5`} aria-label="Identity details">
              {detailLoading && !activeDetail ? (
                <p className="text-muted">Loading identity details…</p>
              ) : activeDetail ? (
                <div className="space-y-5">
                  <div className="flex flex-col gap-5 lg:flex-row">
                    <div className="flex gap-3">
                      <CropBox src={activeDetail.best_face_crop_url} alt="Best face" className="h-40 w-32" />
                      <CropBox src={activeDetail.best_body_crop_url} alt="Best body" className="h-40 w-24" />
                    </div>
                    <div className="min-w-0 flex-1 space-y-3">
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="text-xl font-semibold">{activeDetail.label}</h3>
                        <span className={`${badge} ${sourceBadge(activeDetail.identity_source).cls}`}>
                          {sourceBadge(activeDetail.identity_source).label}
                        </span>
                        <span className="text-xs text-muted">Strictly scoped to video {activeDetail.video_id.slice(0, 8)}</span>
                      </div>
                      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-5 text-sm">
                        <div>
                          <p className="text-muted">First seen</p>
                          <p className={`${mono} text-slate-100`}>{formatClock(activeDetail.first_seen_sec)}</p>
                        </div>
                        <div>
                          <p className="text-muted">Last seen</p>
                          <p className={`${mono} text-slate-100`}>{formatClock(activeDetail.last_seen_sec)}</p>
                        </div>
                        <div>
                          <p className="text-muted">Total duration</p>
                          <p className={`${mono} text-slate-100`}>{formatDwell(activeDetail.total_dwell_sec)}</p>
                        </div>
                        <div>
                          <p className="text-muted">Time span</p>
                          <p className={`${mono} text-slate-100`}>{formatDwell(activeDetail.total_span_sec)}</p>
                        </div>
                        <div>
                          <p className="text-muted">Longest stay</p>
                          <p className={`${mono} text-slate-100`}>{formatDwell(activeDetail.longest_stay_sec)}</p>
                        </div>
                      </div>
                      <div>
                        <p className="text-xs text-muted">Track IDs</p>
                        <div className="mt-1 flex flex-wrap gap-1.5">
                          {activeDetail.track_ids.map(t => (
                            <span key={t} className={`${badge} bg-cyan-400/10 text-signal ${mono}`}>Track #{t}</span>
                          ))}
                        </div>
                      </div>
                      <div>
                        <p className="text-xs text-muted">Match methods</p>
                        <div className="mt-1 flex flex-wrap gap-1.5">
                          {activeDetail.match_methods.map(m => (
                            <span key={m} className={`${badge} bg-slate-700/40 text-slate-200`}>{methodLabel(m)}</span>
                          ))}
                        </div>
                      </div>
                      {onCrossVideoSearch && (
                        <button
                          type="button"
                          className="inline-flex min-h-10 items-center justify-center gap-2 self-start rounded-lg border border-cyan-400/30 bg-cyan-400/10 px-3 text-sm font-medium text-signal hover:bg-cyan-400/15"
                          onClick={() => onCrossVideoSearch(activeDetail.id)}
                        >
                          Find likely matches in other videos
                        </button>
                      )}
                    </div>
                  </div>

                  <div>
                    <h4 className="mb-3 font-semibold">
                      Appearance history <span className="text-muted">({activeDetail.appearances.length})</span>
                    </h4>
                    <div className="space-y-2">
                      {activeDetail.appearances.map(a => (
                        <div
                          key={a.appearance_id}
                          className="flex flex-col gap-3 rounded-lg border border-edge bg-canvas/50 p-3 sm:flex-row sm:items-center"
                        >
                          <CropBox src={a.face_crop_url || a.best_crop_url} alt="Appearance crop" className="h-20 w-16" />
                          <div className="min-w-0 flex-1 text-sm">
                            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                              <span className={`${mono} font-semibold text-slate-100`}>Track #{a.raw_track_id}</span>
                              <span className={`${mono} text-muted`}>
                                {formatClock(a.entry_sec)} - {formatClock(a.exit_sec)}
                              </span>
                              <span className={`${mono} text-signal`}>{formatDwell(a.duration_sec)}</span>
                              <span className={`${badge} bg-slate-700/40 text-slate-200`}>
                                {methodLabel(a.match_method)}
                                {a.match_method !== "new_profile" ? ` (${Math.round(a.match_confidence * 100)}%)` : ""}
                              </span>
                            </div>
                            {(a.face_similarity !== null || a.body_similarity !== null) && (
                              <p className="mt-1 text-xs text-muted">
                                {a.face_similarity !== null && <>Face sim {a.face_similarity.toFixed(3)} </>}
                                {a.body_similarity !== null && <>Body sim {a.body_similarity.toFixed(3)}</>}
                              </p>
                            )}
                          </div>
                          <button
                            type="button"
                            onClick={() => onJumpToTime(a.entry_sec)}
                            className="inline-flex min-h-11 shrink-0 items-center justify-center rounded-lg border border-edge px-3 text-xs font-medium text-signal hover:bg-cyan-400/10"
                          >
                            Jump to {formatClock(a.entry_sec)}
                          </button>
                        </div>
                      ))}
                      {!activeDetail.appearances.length && (
                        <p className="text-sm text-muted">No appearance records found.</p>
                      )}
                    </div>
                  </div>
                </div>
              ) : null}
            </section>
          )}
        </>
      )}
    </div>
  )
}
