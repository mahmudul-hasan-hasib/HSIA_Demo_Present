import { useEffect, useRef, useState, type ReactNode } from "react"
import {
  API_BASE,
  getPeople,
  getStatus,
  getTracks,
  listVideos,
  mediaUrl,
  searchByImage,
  searchByText,
  uploadVideo,
  type Person,
  type SearchHit,
  type TrackSeries,
  type VideoJob,
} from "./api"
import BoxOverlayCanvas, { type DrawableBox } from "./components/BoxOverlayCanvas"

const paths: Record<string, ReactNode> = {
  radar: <><path d="M4 9V5a1 1 0 0 1 1-1h4m6 0h4a1 1 0 0 1 1 1v4m0 6v4a1 1 0 0 1-1 1h-4m-6 0H5a1 1 0 0 1-1-1v-4"/><circle cx="12" cy="12" r="3"/><path d="m12 12 5-5"/></>,
  video: <><rect x="3" y="5" width="13" height="14" rx="2"/><path d="m16 10 5-3v10l-5-3"/></>,
  users: <><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2m20 0v-2a4 4 0 0 0-3-4m-3-12a4 4 0 0 1 0 8"/><circle cx="9" cy="7" r="4"/></>,
  chevron: <path d="m9 18 6-6-6-6"/>, down: <path d="m6 9 6 6 6-6"/>,
  upload: <><path d="M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5"/></>,
  play: <path d="M8 5v14l11-7z" fill="currentColor" strokeLinejoin="round"/>,
  pause: <><path d="M9 5v14M15 5v14" strokeWidth="3"/></>,
  back: <><path d="M6 5v14m12-13L9 12l9 6z"/></>,
  next: <><path d="M18 5v14M6 6l9 6-9 6z"/></>,
  expand: <path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>,
  image: <><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8" cy="9" r="1.5"/><path d="m4 16 5-4 4 4 3-3 5 4"/></>,
  text: <path d="M4 6V4h16v2M12 4v16m-4 0h8"/>,
  sliders: <><path d="M4 7h7m4 0h5M4 17h4m4 0h8"/><circle cx="13" cy="7" r="2"/><circle cx="10" cy="17" r="2"/></>,
  search: <><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4"/></>,
  clock: <><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></>,
  folder: <path d="M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>,
  panel: <><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></>,
  close: <path d="m6 6 12 12M18 6 6 18"/>,
  activity: <path d="M3 12h4l3-7 4 14 3-7h4"/>,
  repeat: <path d="m17 2 4 4-4 4m4-4H7a4 4 0 0 0-4 4m4 12-4-4 4-4m-4 4h14a4 4 0 0 0 4-4"/>,
}

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" className="shrink-0">{paths[name]}</svg>
}

const pane = "rounded-xl border border-edge bg-panel"
const iconButton = 'inline-grid size-11 shrink-0 place-items-center rounded-lg text-muted hover:bg-white/8 hover:text-white'
const primary = 'inline-flex min-h-11 items-center justify-center gap-2 rounded-lg bg-[#22d3ee] px-4 font-semibold text-[#07151e] hover:bg-cyan-200 disabled:cursor-not-allowed disabled:opacity-60'
const field = 'min-h-11 rounded-lg border border-edge bg-[#0b1220] px-3 text-slate-100 placeholder:text-muted outline-offset-2'
const badge = 'inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs font-semibold'
const mono = 'font-mono tabular-nums'
const chips = ['Stayed > 2 mins', 'Repeat Visitors (2+)', 'Morning']
const tabs = [{ label: 'Visual Image Search', icon: 'image' }, { label: 'Text Attribute Search', icon: 'text' }, { label: 'Dwell & Visit Filters', icon: 'sliders' }]
const models = [
  { value: 'yolo26m.pt', label: 'YOLO26-Medium (Recommended)' },
  { value: 'yolo26s.pt', label: 'YOLO26-Small' },
  { value: 'yolo26n.pt', label: 'YOLO26-Nano (Fastest)' },
]

const pad = (v: number) => String(Math.floor(v)).padStart(2, '0')
const pid = (v: number) => String(v).padStart(3, '0')
const clock = (v: number) => `${pad(Math.floor(v / 3600))}:${pad(Math.floor(v / 60) % 60)}:${pad(Math.floor(v) % 60)}`
const dwell = (v: number) => `${pad(Math.floor(v / 60))}m ${pad(Math.floor(v) % 60)}s`
const short = (v: number) => `${pad(Math.floor(v / 60))}:${pad(Math.floor(v) % 60)}`
const totalStay = (p: Person) => p.total_dwell_sec

function Thumb({ src, className = '' }: { src: string; className?: string }) {
  return <span aria-hidden="true" className={`relative grid shrink-0 place-items-center overflow-hidden rounded-md bg-[#253546] ${className}`}>
    <Icon name="users" size={16}/>
    {src && <img alt="" src={mediaUrl(src)} onError={e => { e.currentTarget.hidden = true }} draggable={false} className="absolute inset-0 size-full object-cover"/>}
  </span>
}

function App() {
  const [view, setView] = useState<'work' | 'gallery'>('work')
  const [collapsed, setCollapsed] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [overlays, setOverlays] = useState(true)
  const [time, setTime] = useState(0)
  const [tab, setTab] = useState(1)
  const [query, setQuery] = useState('')
  const [filters, setFilters] = useState<string[]>([])
  const [selected, setSelected] = useState<number | null>(null)
  const [reference, setReference] = useState('')
  const [referenceName, setReferenceName] = useState('')
  const [referenceFile, setReferenceFile] = useState<File | null>(null)
  const [searching, setSearching] = useState(false)
  const [searchHits, setSearchHits] = useState<SearchHit[] | null>(null)
  const [minSearch, setMinSearch] = useState(0)
  const [galleryQuery, setGalleryQuery] = useState('')
  const [minDwell, setMinDwell] = useState(0)
  const [sort, setSort] = useState('Longest Stay')
  const [expanded, setExpanded] = useState<number[]>([])
  const [galleryLimit, setGalleryLimit] = useState(12)

  const [jobs, setJobs] = useState<VideoJob[]>([])
  const [activeVideoId, setActiveVideoId] = useState('')
  const [currentJob, setCurrentJob] = useState<VideoJob | null>(null)
  const [people, setPeople] = useState<Person[]>([])
  const [galleryPeople, setGalleryPeople] = useState<Person[]>([])
  const [galleryTotal, setGalleryTotal] = useState(0)
  const [trackSeries, setTrackSeries] = useState<TrackSeries[]>([])
  const [visibleBoxes, setVisibleBoxes] = useState<DrawableBox[]>([])
  const [apiError, setApiError] = useState('')
  const [videoError, setVideoError] = useState(false)

  const [file, setFile] = useState<File | null>(null)
  const [configError, setConfigError] = useState('')
  const [progress, setProgress] = useState(0)
  const [processing, setProcessing] = useState(false)
  const [uploadJob, setUploadJob] = useState<VideoJob | null>(null)
  const [confidence, setConfidence] = useState(.45)
  const [similarity, setSimilarity] = useState(.75)
  const [model, setModel] = useState('yolo26m.pt')

  const dialog = useRef<HTMLDialogElement>(null)
  const screen = useRef<HTMLDivElement>(null)
  const video = useRef<HTMLVideoElement>(null)

  const duration = currentJob?.duration_sec || 0
  const fps = currentJob?.fps || 25
  const activePerson = people.find(p => p.id === selected) ?? people[0] ?? null
  const kpis = currentJob?.kpis
  const sortBy = sort === 'Most Visits' ? 'visits' : sort === 'Earliest Entry' ? 'entry' : 'dwell'
  const hasVideo = !!activeVideoId && !!currentJob
  const cropByPerson = new Map(people.map(p => [p.id, p.crop_url]))

  function searchFilters() {
    return {
      min_dwell_sec: minSearch * 60,
      min_visits: filters.includes(chips[1]) ? 2 : 0,
      stayed_gt_sec: filters.includes(chips[0]) ? 120 : 0,
      morning_only: filters.includes(chips[2]),
    }
  }

  function localMatches(): SearchHit[] {
    const f = searchFilters()
    return people
      .filter(p => p.total_dwell_sec >= f.min_dwell_sec && p.total_visits >= f.min_visits && p.longest_stay_sec >= f.stayed_gt_sec && (!f.morning_only || p.morning))
      .sort((a, b) => b.mean_similarity - a.mean_similarity || b.total_dwell_sec - a.total_dwell_sec)
      .map(p => ({
        person: p,
        similarity_pct: Math.round(p.mean_similarity * 100),
        score: p.mean_similarity,
        jump_to_timestamps: p.visits.map(v => v.entry_sec),
        best_match_visit: p.visits[0]?.entry_sec ?? null,
      }))
  }
  const results = searchHits ?? (query.trim() || filters.length || minSearch ? localMatches() : localMatches().slice(0, 6))
  const gallery = galleryPeople.filter(p => pid(p.id).includes(galleryQuery.toLowerCase().replace(/person|#|\s/g, '')))

  async function refreshJobs() {
    try {
      setJobs(await listVideos())
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Cannot reach FastAPI backend')
    }
  }

  async function loadVideo(videoId: string) {
    try {
      const status = await getStatus(videoId)
      setCurrentJob(status)
      setApiError('')
      if (status.status === 'completed') {
        const [data, trackData] = await Promise.all([
          getPeople(videoId, { limit: 2000 }),
          getTracks(videoId),
        ])
        setPeople(data.people)
        setTrackSeries(trackData.tracks)
        setSelected(prev => prev && data.people.some(p => p.id === prev) ? prev : data.people[0]?.id ?? null)
      } else {
        setPeople([])
        setTrackSeries([])
        setSelected(null)
      }
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Could not load video')
    }
  }

  useEffect(() => {
    void (async () => {
      try {
        const list = await listVideos()
        setJobs(list)
        const ready = list.find(j => j.status === 'completed') ?? list[0]
        if (ready) setActiveVideoId(ready.id)
        else setApiError('No indexed footage yet. Upload a video to start.')
      } catch (err) {
        setApiError(`Backend unreachable at ${API_BASE}. Start uvicorn on port 8000.`)
      }
    })()
  }, [])

  useEffect(() => {
    if (!activeVideoId) return
    setTime(0)
    setPlaying(false)
    setVideoError(false)
    setSearchHits(null)
    setVisibleBoxes([])
    setTrackSeries([])
    void loadVideo(activeVideoId)
  }, [activeVideoId])

  useEffect(() => {
    if (!activeVideoId || !currentJob || (currentJob.status !== 'queued' && currentJob.status !== 'processing')) return
    const timer = setInterval(() => {
      void (async () => {
        const status = await getStatus(activeVideoId).catch(() => null)
        if (!status) return
        setCurrentJob(status)
        if (status.status === 'completed' || status.status === 'failed') {
          void loadVideo(activeVideoId)
          void refreshJobs()
        }
      })()
    }, 2000)
    return () => clearInterval(timer)
  }, [activeVideoId, currentJob?.status])

  useEffect(() => {
    if (!processing || !uploadJob) return
    const timer = setInterval(() => {
      void (async () => {
        try {
          const status = await getStatus(uploadJob.id)
          setUploadJob(status)
          setProgress(status.progress_pct)
          if (status.status === 'completed') {
            setProcessing(false)
            void refreshJobs()
            setActiveVideoId(status.id)
            dialog.current?.close()
          } else if (status.status === 'failed') {
            setProcessing(false)
            setConfigError(status.error_message || 'Processing failed')
          }
        } catch (err) {
          setProcessing(false)
          setConfigError(err instanceof Error ? err.message : 'Lost connection to backend')
        }
      })()
    }, 800)
    return () => clearInterval(timer)
  }, [processing, uploadJob?.id])

  useEffect(() => {
    if (!activeVideoId) return
    const timer = setTimeout(() => {
      void getPeople(activeVideoId, {
        sort_by: sortBy,
        min_dwell_sec: minDwell * 60,
        search_id: galleryQuery,
        limit: 1000,
      }).then(data => { setGalleryPeople(data.people); setGalleryTotal(data.total) }).catch(() => {})
    }, 150)
    return () => clearTimeout(timer)
  }, [activeVideoId, sortBy, minDwell, galleryQuery, people])

  useEffect(() => {
    if (!activeVideoId || !query.trim() || tab === 2) {
      if (!referenceFile || tab !== 0) setSearchHits(null)
      return
    }
    const timer = setTimeout(() => {
      setSearching(true)
      void searchByText(activeVideoId, query.trim(), searchFilters())
        .then(data => setSearchHits(data.results))
        .catch(() => setSearchHits(null))
        .finally(() => setSearching(false))
    }, 350)
    return () => clearTimeout(timer)
  }, [activeVideoId, query, tab, filters, minSearch])

  useEffect(() => {
    if (!playing || !hasVideo || view !== 'work') return
    const interval = window.setInterval(() => setTime(t => Math.min(duration, t + .25 * speed)), 250)
    return () => window.clearInterval(interval)
  }, [playing, hasVideo, view, speed, duration])

  useEffect(() => { if (duration > 0 && time >= duration) setPlaying(false) }, [time, duration])

  function seek(value: number) {
    const maxTime = duration || (video.current && Number.isFinite(video.current.duration) ? video.current.duration : 0)
    const next = Math.max(0, Math.min(maxTime || value, value))
    setTime(next)
    if (video.current) {
      try { video.current.currentTime = next } catch {}
    }
  }
  function togglePlay() {
    if (!video.current) return
    if (video.current.paused) {
      if (duration && video.current.currentTime >= duration) seek(0)
      void video.current.play().catch(() => setVideoError(true))
    } else video.current.pause()
  }
  function jump(person: Person, moment: number) {
    setSelected(person.id)
    setView('work')
    video.current?.pause()
    seek(moment)
  }
  function acceptReference(next?: File) {
    if (!next || !next.type.startsWith('image/')) return
    if (reference) URL.revokeObjectURL(reference)
    setReference(URL.createObjectURL(next))
    setReferenceName(next.name)
    setReferenceFile(next)
    setQuery('')
    setTab(0)
    if (activeVideoId) {
      setSearching(true)
      void searchByImage(activeVideoId, next, searchFilters())
        .then(data => setSearchHits(data.results))
        .catch(() => setSearchHits(null))
        .finally(() => setSearching(false))
    }
  }
  function acceptVideo(next?: File) {
    if (!next || processing) return
    if (!/\.(mp4|mkv|avi)$/i.test(next.name)) { setConfigError('Choose an MP4, MKV, or AVI file.'); return }
    setFile(next); setProgress(0); setConfigError('')
  }
  function changeView(next: 'work' | 'gallery') {
    if (next !== 'work') { video.current?.pause(); setPlaying(false) }
    setView(next)
  }
  async function startProcessing() {
    if (!file) return
    setConfigError('')
    setProcessing(true)
    setProgress(0)
    try {
      const job = await uploadVideo(file, {
        model_name: model,
        conf_threshold: confidence,
        reid_threshold: similarity,
      })
      setUploadJob(job)
      void refreshJobs()
    } catch (err) {
      setProcessing(false)
      setConfigError(err instanceof Error ? err.message : 'Upload failed')
    }
  }

  return <div className="min-h-screen lg:flex">
    <aside className={`sticky top-0 z-20 flex flex-col border-b border-edge bg-[#0e1420] lg:h-screen lg:shrink-0 lg:border-r lg:border-b-0 ${collapsed?'lg:w-[72px]':'lg:w-[218px]'}`}>
      <div className="flex min-h-[69px] items-center gap-3 border-b border-edge/75 px-4 lg:px-[17px]">
        <div className="grid size-9 shrink-0 place-items-center rounded-[10px] border border-cyan-400/30 bg-cyan-400/12 text-signal"><Icon name="radar" size={22}/></div>
        <div className={collapsed?'lg:hidden':''}><div className="text-[21px] leading-none font-bold tracking-[-.055em]">Vigil<span className="text-signal">AI</span></div><div className="mt-1 text-xs font-medium tracking-wide text-muted">Video Intelligence</div></div>
        <button type="button" className={`${iconButton} ml-auto lg:hidden`} aria-label={collapsed?'Expand navigation':'Collapse navigation'} aria-expanded={!collapsed} onClick={()=>setCollapsed(v=>!v)}><Icon name="panel"/></button>
      </div>
      <nav aria-label="Workspace" className={`gap-1 px-3 py-2 lg:flex lg:flex-col lg:pt-7 ${collapsed?'hidden':'flex'}`}>
        <div className={`px-2 pb-2 text-xs font-semibold tracking-[.15em] text-muted max-lg:hidden ${collapsed?'lg:hidden':''}`}>WORKSPACE</div>
        {[{key:'work',label:'Investigation',icon:'radar'},{key:'gallery',label:'People Analytics',icon:'users'}].map(item=><button key={item.key} title={item.label} aria-current={view===item.key?'page':undefined} aria-label={item.label} onClick={()=>changeView(item.key as 'work'|'gallery')} className={`flex min-h-11 items-center gap-3 rounded-lg border px-3 text-left font-medium ${view===item.key?'border-cyan-400/22 bg-cyan-400/11 text-signal':'border-transparent text-muted hover:bg-white/5 hover:text-slate-100'}`}><Icon name={item.icon}/><span className={collapsed?'lg:hidden':''}>{item.label}</span></button>)}
      </nav>
      <div className="mt-auto hidden lg:block">
        <div className={`mx-3 mb-4 rounded-lg border border-edge bg-[#111a28] p-3 ${collapsed?'px-0 text-center':''}`} title="FastAPI processing backend"><div className="flex items-center justify-center gap-2 text-xs font-semibold text-emerald-300"><span className="size-2 shrink-0 rounded-full bg-emerald-400"/><span className={collapsed?'hidden':''}>Live backend</span></div>{!collapsed&&<p className="mt-1.5 text-center text-xs text-muted">{currentJob?.device || 'FastAPI'} · port 8000</p>}</div>
        <button type="button" title={collapsed?'Expand sidebar':'Collapse sidebar'} aria-label={collapsed?'Expand sidebar':'Collapse sidebar'} aria-expanded={!collapsed} onClick={()=>setCollapsed(v=>!v)} className="flex min-h-14 w-full items-center gap-3 border-t border-edge px-6 text-left text-muted hover:bg-white/5 hover:text-slate-100"><Icon name="panel"/>{!collapsed&&'Collapse sidebar'}</button>
      </div>
    </aside>

    <div className="min-w-0 flex-1">
      <header className="flex min-h-[69px] flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-edge bg-[#0d1320] px-4 py-2 sm:px-7">
        <div className="flex min-w-0 flex-wrap items-center gap-2 text-muted"><Icon name="folder" size={16}/><span>Projects</span><Icon name="chevron" size={14}/><div className="relative min-w-0"><select aria-label="Select footage" value={activeVideoId} onChange={e=>setActiveVideoId(e.target.value)} className="min-h-11 max-w-[min(56vw,300px)] appearance-none rounded-md bg-transparent pr-6 pl-1 font-medium text-slate-100"><option value="">Select footage…</option>{jobs.map(job=><option key={job.id} value={job.id}>{job.original_name}</option>)}</select><span className="pointer-events-none absolute top-1/2 right-1 -translate-y-1/2"><Icon name="down" size={13}/></span></div></div>
        <div className="flex flex-wrap items-center gap-3">
          <span className={`hidden rounded-md border border-edge px-2.5 py-1.5 text-xs text-muted xl:inline ${mono}`}>{currentJob?.width ? `${currentJob.width}×${currentJob.height}  •  ${Math.round(currentJob.fps)} FPS  •  ${clock(currentJob.duration_sec)}` : 'Awaiting footage'}</span>
          <span className={`${badge} ${currentJob?.status==='completed'?'border border-emerald-400/20 bg-emerald-400/10 text-emerald-300':currentJob?.status==='failed'?'border border-rose-400/20 bg-rose-400/10 text-rose-300':'border border-edge bg-canvas text-muted'}`}><span className="size-1.5 rounded-full bg-current"/>{currentJob?.status==='completed'?'Processed':currentJob?.status==='failed'?'Failed':currentJob?.status==='processing'?'Processing':'No footage'}</span>
          <button className={primary} onClick={()=>dialog.current?.showModal()}><Icon name="upload" size={16}/>Upload New Footage</button>
        </div>
      </header>

      <main className="mx-auto max-w-[1650px] px-4 pt-6 pb-8 sm:px-7">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
          <div><div className="mb-2 flex items-center gap-2 text-xs font-semibold tracking-[.16em] text-signal uppercase"><span className="h-px w-4 bg-signal"/>{view==='work'?'Investigation workspace':'People intelligence'}</div><h1 className="text-[25px] leading-tight font-bold tracking-[-.035em] sm:text-[30px]">{view==='work'?'Video Investigation & Human Search':'People & Dwell-Time Analytics'}</h1><p className="mt-1.5 text-muted">{view==='work'?'Review footage, find people, and jump directly to key moments.':'Explore visits and time spent in the camera�?Ts field of view.'}</p></div>
          {apiError && <p role="alert" className="rounded-lg border border-amber-400/30 bg-amber-400/10 px-3 py-2 text-xs text-amber-300">{apiError}</p>}
          {currentJob?.status==='failed' && currentJob.error_message && <p role="alert" className="max-w-xl rounded-lg border border-rose-400/30 bg-rose-400/10 px-3 py-2 text-xs text-rose-300">Processing failed: {currentJob.error_message}</p>}
        </div>

        {view==='work' ? <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1.82fr)_minmax(380px,1fr)]">
          <div className="min-w-0 space-y-5">
            <section className={`${pane} overflow-hidden`} aria-label="CCTV player">
              <div className="flex min-h-13 flex-wrap items-center justify-between gap-x-3 gap-y-1 px-4 py-2">
                <div className="flex items-center gap-2.5 font-semibold"><Icon name="video" size={18}/>{currentJob?.original_name ?? 'No footage selected'}</div>
                {hasVideo&&<span className={`${badge} border border-edge bg-canvas text-muted ${mono}`}><span className="size-1.5 rounded-full bg-signal"/> CAM-04</span>}
              </div>
              <div ref={screen} className="relative aspect-video overflow-hidden bg-[#202c37]">
                {hasVideo ? <>{videoError&&<div className="absolute inset-0 z-10 grid place-items-center bg-canvas px-4 text-center text-muted">This video format cannot be played in this browser. Try an MP4 encoded for web playback.</div>}
                  <video ref={video} src={mediaUrl(currentJob.video_url)} className="size-full object-contain" playsInline onLoadedMetadata={e=>{e.currentTarget.playbackRate=speed;e.currentTarget.currentTime=time}} onError={()=>setVideoError(true)} onTimeUpdate={e=>setTime(e.currentTarget.currentTime)} onPlay={()=>setPlaying(true)} onPause={()=>setPlaying(false)} onEnded={()=>setPlaying(false)}/>
                  <BoxOverlayCanvas videoRef={video} containerRef={screen} tracks={trackSeries} enabled={overlays && hasVideo} selectedId={selected} onVisibleChange={setVisibleBoxes}/>
                </>
                  : <div className="absolute inset-0 grid place-items-center px-4 text-center text-muted"><div><p>Upload CCTV footage to index people, dwell time, and appearances.</p><button className={`${primary} mt-4`} onClick={()=>dialog.current?.showModal()}><Icon name="upload" size={16}/>Upload Footage</button></div></div>}
              </div>
              <div className="px-4 pt-3 pb-2">
                <div className="relative h-8">
                  <div className="pointer-events-none absolute top-[15px] right-0 left-0 h-1 rounded bg-[#2a3648]"><div className="h-full rounded bg-cyan-400/60" style={{width:`${duration?time/duration*100:0}%`}}/></div>
                  {activePerson?.visits.flatMap((v,i)=>[{t:v.entry_sec,c:'bg-signal'},{t:v.exit_sec,c:'bg-amber-400'}]).map(({t,c},i)=><span key={i} title={clock(t)} className={`pointer-events-none absolute top-[12px] h-2.5 w-[3px] rounded-sm ${c}`} style={{left:`${duration?t/duration*100:0}%`}}/>)}
                  <input aria-label="Scrub footage timeline" type="range" min="0" max={duration||1} step={1/fps} value={time} disabled={!hasVideo} onChange={e=>seek(+e.target.value)} className="absolute inset-0 h-8 w-full cursor-pointer appearance-none bg-transparent [&::-moz-range-thumb]:size-3 [&::-moz-range-thumb]:rounded-full [&::-moz-range-thumb]:border-0 [&::-moz-range-thumb]:bg-signal [&::-webkit-slider-thumb]:size-3 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-signal"/>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1">
                  <div className="flex items-center">
                    <button aria-label={playing?'Pause':'Play'} title={playing?'Pause':'Play'} disabled={!hasVideo} className={`${iconButton} bg-cyan-400/12 text-signal`} onClick={togglePlay}><Icon name={playing?'pause':'play'} size={17}/></button>
                    <button className={iconButton} aria-label="Previous frame" title="Previous frame" disabled={!hasVideo} onClick={()=>{video.current?.pause();seek(time-1/fps)}}><Icon name="back" size={17}/></button>
                    <button className={iconButton} aria-label="Next frame" title="Next frame" disabled={!hasVideo} onClick={()=>{video.current?.pause();seek(time+1/fps)}}><Icon name="next" size={17}/></button>
                    <span className={`ml-1 text-xs text-muted ${mono}`}><span className="text-slate-100">{clock(time)}</span> / {clock(duration)}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <select title="Playback speed" aria-label="Playback speed" value={speed} onChange={e=>{const s=+e.target.value;setSpeed(s);if(video.current) video.current.playbackRate=s}} className="min-h-11 rounded-md bg-transparent px-1.5 text-slate-200"><option value={1}>1×</option><option value={2}>2×</option><option value={4}>4×</option></select>
                    <button role="switch" aria-checked={overlays} onClick={()=>setOverlays(v=>!v)} className="flex min-h-11 items-center gap-2 rounded-md px-1 text-muted hover:text-white"><span className={`flex h-[17px] w-[31px] items-center rounded-full p-0.5 ${overlays?'justify-end bg-signal':'bg-slate-600'}`}><span className={`size-[13px] rounded-full ${overlays?'bg-canvas':'bg-white'}`}/></span><span>AI Overlays</span></button>
                    <button className={iconButton} aria-label="Full screen" title="Full screen" onClick={()=>{if(document.fullscreenElement) void document.exitFullscreen(); else void screen.current?.requestFullscreen().catch(()=>{})}}><Icon name="expand" size={17}/></button>
                  </div>
                </div>
              </div>
            </section>
            <section className={`${pane} p-4`} aria-labelledby="current-frame">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2"><h2 id="current-frame" className="flex items-center gap-2 font-semibold"><span className="text-signal"><Icon name="users" size={17}/></span>Detected People in Current Frame</h2><span className={`${badge} border border-edge bg-canvas text-muted`}>{visibleBoxes.length} detected</span></div>
              {!hasVideo ? <p className="text-muted">Upload and index a video to see live detections.</p>
                : visibleBoxes.length === 0 ? <p className="text-muted">No people detected in this frame.</p>
                : <div className="flex gap-2.5 overflow-x-auto pb-0.5">{visibleBoxes.map(box=><button key={`${box.global_id}-${box.visit_number}`} aria-pressed={box.global_id===selected} onClick={()=>setSelected(box.global_id)} className={`flex min-h-[58px] min-w-[130px] flex-1 items-center gap-2.5 rounded-lg border p-1.5 text-left ${box.global_id===selected?'border-cyan-400/55 bg-cyan-400/8':'border-edge bg-canvas/55 hover:border-slate-500'}`}><Thumb src={cropByPerson.get(box.global_id) ?? ""} className="h-10 w-9"/><span><span className="block font-semibold">{box.display_label || `Person #${pid(box.global_id)}`}</span><span className={`mt-0.5 flex items-center gap-1 text-xs text-muted ${mono}`}><Icon name="clock" size={12}/>{short(box.dwell_sec)}</span></span></button>)}</div>}
            </section>
          </div>

          <section className={`${pane} min-w-0 overflow-hidden`} aria-labelledby="search-title">
            <div className="flex items-center gap-2.5 px-4 pt-4 pb-2"><span className="grid size-8 place-items-center rounded-lg bg-cyan-400/10 text-signal"><Icon name="search" size={17}/></span><h2 id="search-title" className="text-base font-semibold tracking-tight">Human Search</h2></div>
            <div role="tablist" aria-label="Search mode" className="grid grid-cols-3 border-b border-edge px-3">
              {tabs.map((t,i)=><button key={t.label} id={`tab-${i}`} role="tab" aria-selected={tab===i} tabIndex={tab===i?0:-1} aria-controls="search-panel" onClick={()=>setTab(i)} onKeyDown={e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();const next=e.key==='Home'?0:e.key==='End'?2:(i+(e.key==='ArrowRight'?1:2))%3;setTab(next);document.getElementById(`tab-${next}`)?.focus()}}} className={`flex min-h-12 items-center justify-center gap-1.5 border-b-2 px-1 text-center text-sm leading-tight font-medium ${tab===i?'border-signal text-signal':'border-transparent text-muted hover:text-white'}`}><span className="hidden sm:block"><Icon name={t.icon} size={14}/></span>{t.label}</button>)}
            </div>
            <div role="tabpanel" id="search-panel" aria-labelledby={`tab-${tab}`} className="space-y-3 px-4 py-4">
              {tab===0&&<div className="flex gap-2.5">
                <label className="flex min-h-[101px] flex-1 cursor-pointer flex-col items-center justify-center gap-1.5 rounded-lg border border-dashed border-[#40536b] bg-canvas/55 px-2 py-2 text-center hover:border-signal focus-within:outline-2 focus-within:outline-signal" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();acceptReference(e.dataTransfer.files[0])}}>
                  <input type="file" accept="image/*" className="sr-only" aria-label="Upload reference photo" onChange={e=>acceptReference(e.target.files?.[0])}/>
                  <span className="text-signal"><Icon name="upload" size={17}/></span><span className="font-medium leading-tight">Drop a reference photo</span><span className="text-xs text-muted">or <span className="text-signal">browse files</span></span>
                </label>
                <button title="Run reference image search" disabled={!referenceFile || !activeVideoId || searching} onClick={()=>{if(referenceFile&&activeVideoId){setSearching(true);void searchByImage(activeVideoId,referenceFile,searchFilters()).then(d=>setSearchHits(d.results)).finally(()=>setSearching(false))}}} className="group flex w-[79px] shrink-0 flex-col items-center justify-center gap-1 rounded-lg border border-edge bg-canvas/55 p-1.5 hover:border-signal disabled:opacity-50">
                  {reference?<img src={reference} onError={e=>{e.currentTarget.hidden=true}} alt={referenceName} className="h-[65px] w-12 rounded-md object-cover"/>:<Thumb src="" className="h-[65px] w-12"/>}<span className="text-xs text-muted group-hover:text-signal">Reference</span>
                </button>
              </div>}
              {searching&&<p role="status" className="text-muted">Searching embeddings…</p>}
              {tab!==2 ? <div className="relative"><span className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-muted"><Icon name="search" size={16}/></span><input aria-label="Search text attributes" placeholder="e.g., black jacket and backpack" value={query} onChange={e=>setQuery(e.target.value)} className={`${field} w-full pl-9`}/></div> : <label className="block text-muted"><span className="flex justify-between">Minimum dwell time <span className={`${mono} text-signal`}>{minSearch} min</span></span><input type="range" min={0} max={30} value={minSearch} onChange={e=>{setMinSearch(+e.target.value);setSearchHits(null)}} className="h-11 w-full"/></label>}
              <div className="flex flex-wrap gap-1.5">{chips.map((c,i)=><button key={c} aria-pressed={filters.includes(c)} onClick={()=>{setFilters(v=>v.includes(c)?v.filter(x=>x!==c):[...v,c]);setSearchHits(null)}} className={`flex min-h-11 items-center gap-1 rounded-md border px-2 leading-tight ${filters.includes(c)?'border-cyan-400/45 bg-cyan-400/12 text-signal':'border-edge bg-canvas/45 text-muted hover:border-slate-500 hover:text-white'}`}><span className="hidden min-[1380px]:inline-flex"><Icon name={i===1?'repeat':'clock'} size={12}/></span>{c}</button>)}</div>
            </div>
            <div className="border-t border-edge px-4 pt-3.5 pb-4">
              <div className="mb-3 flex items-center justify-between gap-1"><h3 className="font-semibold">Search Results <span className={`${badge} ml-1 bg-cyan-400/10 text-signal ${mono}`}>{results.length}</span></h3><span className="text-xs text-muted">Ranked by similarity</span></div>
              <div className="max-h-[323px] space-y-2.5 overflow-y-auto pr-1">
                {results.length===0&&<p className="rounded-lg border border-edge p-4 text-muted">{!activeVideoId?'Upload footage to search people.':'No people match the current search. Try changing your filters.'}</p>}
                {results.map(hit=><article key={hit.person.id} className={`flex gap-2.5 rounded-lg border bg-[#0d1523] p-2.5 ${hit.person.id===selected?'border-cyan-400/40':'border-edge'}`}>
                  <Thumb src={hit.person.crop_url} className="h-[74px] w-[54px]"/>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center justify-between gap-1"><h4 className="font-semibold">Person #{pid(hit.person.id)}</h4><span className={`${badge} bg-emerald-400/12 text-emerald-300 ${mono}`}>{hit.similarity_pct}% Match</span></div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1"><span className={`${badge} ${hit.person.total_visits>1?'bg-amber-400/10 text-amber-300':'bg-slate-700/50 text-slate-200'}`}>{hit.person.total_visits} {hit.person.total_visits===1?'Visit':'Visits'}</span><span className="text-muted">Total Stay: <span className={`${mono} text-xs text-slate-200`}>{dwell(totalStay(hit.person))}</span></span></div>
                    <div className="mt-1 flex flex-wrap gap-1">{hit.jump_to_timestamps.map(t=><button key={t} aria-label={`Jump to ${clock(t)} for person ${pid(hit.person.id)}`} onClick={()=>jump(hit.person,t)} className={`flex min-h-11 items-center gap-1 rounded-md px-1 text-xs hover:bg-white/8 ${hit.person.id===selected&&Math.abs(time-t)<1?'text-signal':'text-muted hover:text-white'} ${mono}`}><Icon name="play" size={10}/>{clock(t)}</button>)}</div>
                  </div>
                </article>)}
              </div>
            </div>
          </section>
        </div> : <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {[{title:'Total Unique People',value:kpis?.total_unique_people ?? 0,icon:'users'},{title:'Total Appearances / Visits',value:kpis?.total_appearances ?? 0,icon:'repeat'},{title:'Average Dwell Time',value:dwell(kpis?.average_dwell_sec ?? 0),icon:'clock'},{title:'Longest Single Stay',value:dwell(kpis?.longest_stay_sec ?? 0),icon:'activity',note:kpis?.longest_stay_person_id?`Person #${pid(kpis.longest_stay_person_id)}`:undefined}].map(k=><div className={`${pane} p-4`} key={k.title}><div className="flex items-center gap-2 text-muted"><span className="text-signal"><Icon name={k.icon} size={17}/></span>{k.title}</div><div className={`mt-3 text-2xl font-semibold ${mono}`}>{k.value}</div>{k.note&&<p className="mt-1 text-muted">{k.note}</p>}</div>)}
          </div>
          <div className={`${pane} my-5 grid gap-4 p-4 md:grid-cols-3`}>
            <label className="grid gap-1.5 text-muted">Search by ID<input className={field} placeholder="e.g., #019" value={galleryQuery} onChange={e=>{setGalleryQuery(e.target.value);setGalleryLimit(12)}}/></label>
            <label className="grid gap-1.5 text-muted">Sort by<select className={field} value={sort} onChange={e=>{setSort(e.target.value);setGalleryLimit(12)}}>{['Longest Stay','Most Visits','Earliest Entry'].map(s=><option key={s}>{s}</option>)}</select></label>
            <label className="grid gap-1.5 text-muted"><span className="flex justify-between gap-2">Minimum Dwell Time <span className={`${mono} text-signal`}>{minDwell} min</span></span><input className="h-11 w-full" type="range" min={0} max={30} value={minDwell} onChange={e=>{setMinDwell(+e.target.value);setGalleryLimit(12)}}/></label>
          </div>
          <div className="mb-3 flex items-center justify-between gap-2"><h2 className="text-lg font-semibold">Person Profiles</h2><span className="text-muted">{galleryTotal} people · {currentJob?.original_name ?? 'No footage'}</span></div>
          <div className="grid items-start gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {gallery.slice(0,galleryLimit).map(p=><article key={p.id} className={`${pane} overflow-hidden p-3`}><Thumb src={p.crop_url} className="mx-auto h-40 w-full max-w-52"/><div className="mt-3 flex flex-wrap items-center justify-between gap-2"><h3 className="font-semibold">Person #{pid(p.id)}</h3><span className={`${badge} bg-amber-400/10 text-amber-300`}>{p.total_visits} {p.total_visits===1?'Visit':'Visits'}</span></div>{p.description&&<p className="mt-1 line-clamp-2 text-xs text-muted">{p.description}</p>}<dl className="mt-3 grid grid-cols-2 gap-2 border-y border-edge py-3 text-muted"><div><dt>Total Dwell</dt><dd className={`${mono} mt-1 text-slate-100`}>{dwell(p.total_dwell_sec)}</dd></div><div><dt>First Seen</dt><dd className={`${mono} mt-1 text-slate-100`}>{clock(p.first_seen_sec)}</dd></div></dl>
              <button aria-expanded={expanded.includes(p.id)} className="flex min-h-11 w-full items-center justify-between gap-2 rounded text-muted hover:text-white" onClick={()=>setExpanded(v=>v.includes(p.id)?v.filter(id=>id!==p.id):[...v,p.id])}>Visit timeline<Icon name={expanded.includes(p.id)?'down':'chevron'} size={15}/></button>
              {expanded.includes(p.id)&&<div className="mb-3 space-y-2">{p.visits.map(v=><div key={v.visit_id}><div className="flex justify-between gap-2 text-muted"><span>Visit {v.visit_number} · {clock(v.entry_sec)}</span><span className={mono}>{dwell(v.duration_sec)}</span></div><div className="mt-1 h-1.5 rounded-full bg-edge"><div className="h-full rounded-full bg-signal" style={{width:`${v.duration_sec/Math.max(1,p.longest_stay_sec)*100}%`}}/></div></div>)}</div>}
              <button onClick={()=>jump(p,p.visits[0]?.entry_sec ?? 0)} className="flex min-h-11 w-full items-center justify-center gap-2 rounded-lg border border-edge text-signal hover:bg-cyan-400/10"><Icon name="play" size={14}/>View in Video</button>
            </article>)}
          </div>
          {!gallery.length&&<p className={`${pane} p-5 text-muted`}>No profiles match your filters.</p>}
          {gallery.length>galleryLimit&&<button className="mt-5 min-h-11 rounded-lg border border-edge px-4 text-signal hover:bg-cyan-400/10" onClick={()=>setGalleryLimit(v=>v+12)}>Load more profiles</button>}
        </>}
      </main>
    </div>

    <dialog ref={dialog} aria-labelledby="upload-title" className={`${pane} fixed inset-0 m-auto max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] max-w-lg overflow-y-auto p-5 text-slate-100 shadow-2xl backdrop:bg-[#050810]/80 backdrop:backdrop-blur-sm sm:p-6`}>
      <div className="mb-4 flex items-start justify-between gap-3"><div><h2 id="upload-title" className="text-xl font-semibold">Upload & AI Processing</h2><p className="mt-1 text-muted">YOLO26 + BoT-SORT tracking, OSNet Re-ID, and OpenCLIP indexing.</p></div><button className={iconButton} aria-label="Close upload" onClick={()=>dialog.current?.close()}><Icon name="close"/></button></div>
      <label onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();acceptVideo(e.dataTransfer.files[0])}} className="flex min-h-28 cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-[#40536b] bg-canvas px-3 text-center hover:border-signal focus-within:outline-2 focus-within:outline-signal"><input type="file" accept=".mp4,.mkv,.avi" disabled={processing} aria-label="Choose footage file" className="sr-only" onChange={e=>acceptVideo(e.target.files?.[0])}/><span className="text-signal"><Icon name="upload" size={20}/></span><span className="max-w-full font-semibold break-all">{file?.name??'Drop a video here or browse files'}</span><span className="text-muted">MP4, MKV, or AVI</span></label>
      {configError&&<p role="alert" className="mt-2 text-amber-300">{configError}</p>}
      <fieldset disabled={processing} className="mt-4 space-y-3">
        <label className="grid gap-1.5 text-muted">Model Selection<select value={model} onChange={e=>setModel(e.target.value)} className={field}>{models.map(m=><option key={m.value} value={m.value}>{m.label}</option>)}</select></label>
        {[{name:'Confidence Threshold',value:confidence,set:setConfidence},{name:'Re-ID Similarity Threshold',value:similarity,set:setSimilarity}].map(s=><label key={s.name} className="block text-muted"><span className="flex justify-between gap-2">{s.name}<span className={`${mono} text-signal`}>{s.value.toFixed(2)}</span></span><input type="range" min="0.05" max="1" step=".01" value={s.value} onChange={e=>s.set(+e.target.value)} className="h-11 w-full"/></label>)}
      </fieldset>
      <div className="mt-1 rounded-lg border border-edge bg-canvas p-3"><div className="mb-2 flex flex-wrap justify-between gap-1 text-muted"><span>{progress===100?'Indexing complete':uploadJob?.stage ?? 'Indexing Human Embeddings'}</span><span className={`${mono} text-signal`}>{Math.round(progress)}%</span></div><div role="progressbar" aria-label="Indexing progress" aria-valuenow={Math.round(progress)} className="h-2 overflow-hidden rounded-full bg-edge"><div className="h-full rounded-full bg-signal" style={{width:`${progress}%`}}/></div><p className="mt-2 text-muted">{uploadJob ? `${uploadJob.detected_count} unique people detected` : 'Processing runs on the FastAPI backend.'}</p></div>
      <div className="mt-4 flex flex-wrap justify-end gap-2"><button className={`${iconButton} w-auto px-3`} onClick={()=>dialog.current?.close()}>{progress===100?'Done':'Close'}</button><button className={primary} disabled={!file||processing} onClick={()=>void startProcessing()}><Icon name="activity" size={16}/>{processing?'Processing…':'Start Processing'}</button></div>
    </dialog>
  </div>
}

export default App
