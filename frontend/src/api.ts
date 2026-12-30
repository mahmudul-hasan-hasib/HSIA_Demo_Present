export const API_BASE =
  ((import.meta.env.VITE_API_BASE as string | undefined)?.trim() ?? "").replace(/\/$/, "")

export type Visit = {
  visit_id: number
  visit_number: number
  raw_track_id: number
  entry_sec: number
  exit_sec: number
  duration_sec: number
  entry_frame: number
  exit_frame: number
  best_crop_url: string
  bbox_timeline: {
    frame_idx: number
    frame_sec: number
    bbox: [number, number, number, number]
    conf: number
  }[]
}

export type Person = {
  id: number
  display_number?: number
  person_index?: number
  label: string
  crop_url: string
  description: string
  total_visits: number
  total_dwell_sec: number
  first_seen_sec: number
  last_seen_sec: number
  longest_stay_sec: number
  morning: boolean
  mean_similarity: number
  visits: Visit[]
}

export type Kpis = {
  total_unique_people: number
  total_appearances: number
  average_dwell_sec: number
  longest_stay_sec: number
  longest_stay_person_id: number | null
}

export type VideoJob = {
  id: string
  active_video_id?: string
  filename: string
  original_name: string
  video_url: string
  status: "queued" | "processing" | "completed" | "failed"
  stage: string
  progress_pct: number
  detected_count: number
  visit_count: number
  model_name: string
  conf_threshold: number
  reid_threshold: number
  fps: number
  frame_count: number
  width: number
  height: number
  duration_sec: number
  device: string
  reid_backend: string
  error_message: string | null
  kpis?: Kpis
}

export type Box = {
  global_id: number
  display_label: string
  track_id: number
  visit_number: number
  timestamp?: number
  dwell_sec: number
  confidence: number
  bbox: [number, number, number, number]
  norm_bbox: [number, number, number, number]
  global_person_id?: number
  visit_id?: number
  raw_track_id?: number
  bbox_norm?: [number, number, number, number]
  current_dwell_sec?: number
  conf?: number
  crop_url?: string
}

export type TrackKeyframe = {
  timestamp: number
  bbox: [number, number, number, number]
  norm_bbox?: [number, number, number, number]
  confidence: number
  dwell_sec: number
}

export type TrackSeries = {
  global_id: number
  display_label: string
  track_id: number
  visit_number: number
  keyframes: TrackKeyframe[]
}

export type TracksPayload = {
  fps: number
  duration_sec: number
  width: number
  height: number
  sample_hz: number
  tracks: TrackSeries[]
}

export type SearchHit = {
  person: Person
  similarity_pct: number
  score: number
  jump_to_timestamps: number[]
  best_match_visit: number | null
}

export type SearchFilters = {
  min_dwell_sec?: number
  min_visits?: number
  stayed_gt_sec?: number
  morning_only?: boolean
}

export type UploadConfig = {
  model_name: string
  conf_threshold: number
  reid_threshold: number
}

export function mediaUrl(path: string): string {
  if (!path) return ""
  return /^https?:\/\//.test(path) ? path : `${API_BASE}${path.startsWith("/") ? "" : "/"}${path}`
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, init)
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err
    throw new Error("Backend unavailable. Make sure the API server is running on port 8000.")
  }
  if (!response.ok) {
    let detail = `Request failed (${response.status})`
    try {
      const body = await response.json()
      if (typeof body.detail === "string") detail = body.detail
      else if (body?.detail) detail = JSON.stringify(body.detail)
    } catch {
      // keep status message
    }
    if (response.status === 502 || response.status === 503 || response.status === 504) {
      detail = `Backend unavailable (${response.status}). ${detail}`
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

export function listVideos(signal?: AbortSignal): Promise<VideoJob[]> {
  return request<VideoJob[]>("/api/videos", { signal })
}

export function getStatus(videoId: string, signal?: AbortSignal): Promise<VideoJob> {
  return request<VideoJob>(`/api/videos/${encodeURIComponent(videoId)}/status`, { signal })
}

export function uploadVideo(file: File, config: UploadConfig): Promise<VideoJob> {
  const body = new FormData()
  body.append("file", file)
  body.append("model_name", config.model_name)
  body.append("conf_threshold", String(config.conf_threshold))
  body.append("reid_threshold", String(config.reid_threshold))
  return request<VideoJob>("/api/videos/upload", { method: "POST", body })
}

export function reprocessVideo(videoId: string): Promise<VideoJob> {
  return request<VideoJob>(`/api/videos/${encodeURIComponent(videoId)}/reprocess`, { method: "POST" })
}

export function getPeople(
  videoId: string,
  params: {
    sort_by?: "dwell" | "visits" | "entry"
    min_dwell_sec?: number
    min_visits?: number
    search_id?: string
    morning_only?: boolean
    include_bbox_timeline?: boolean
    limit?: number
    offset?: number
  } = {},
  signal?: AbortSignal,
): Promise<{ total: number; people: Person[] }> {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") query.set(key, String(value))
  }
  const suffix = query.toString() ? `?${query}` : ""
  return request<{ total: number; people: Person[] }>(
    `/api/videos/${encodeURIComponent(videoId)}/people${suffix}`,
    { signal },
  )
}

export type IdentityAppearance = {
  appearance_id: number
  visit_segment_id: number | null
  raw_track_id: number
  entry_sec: number
  exit_sec: number
  duration_sec: number
  best_crop_url: string
  face_crop_url: string
  match_method: string
  match_confidence: number
  face_similarity: number | null
  body_similarity: number | null
}

export type IdentityProfile = {
  id: number
  video_id: string
  identity_key: string
  person_index: number
  label: string
  identity_source: string
  best_face_crop_url: string
  best_body_crop_url: string
  best_face_quality_score: number
  has_face_embedding: boolean
  has_body_embedding: boolean
  embedding_model: string
  identity_confidence: number
  first_seen_sec: number
  last_seen_sec: number
  total_dwell_sec: number
  total_span_sec: number
  longest_stay_sec: number
  appearance_count: number
  track_ids: number[]
  match_methods: string[]
}

export type IdentityDetail = IdentityProfile & {
  appearances: IdentityAppearance[]
}

export function getIdentities(videoId: string, signal?: AbortSignal): Promise<IdentityProfile[]> {
  return request<IdentityProfile[]>(`/api/videos/${encodeURIComponent(videoId)}/identities`, { signal })
}

export function getIdentityDetail(
  videoId: string,
  identityId: number,
  signal?: AbortSignal,
): Promise<IdentityDetail> {
  return request<IdentityDetail>(
    `/api/videos/${encodeURIComponent(videoId)}/identities/${identityId}`,
    { signal },
  )
}

export function buildIdentities(videoId: string): Promise<IdentityProfile[]> {
  return request<IdentityProfile[]>(
    `/api/videos/${encodeURIComponent(videoId)}/identities/build`,
    { method: "POST" },
  )
}

export type FrameBoxesPayload = {
  frame_idx: number
  frame_sec: number
  timestamp?: number
  width: number
  height: number
  boxes: Box[]
}

const frameBoxCache = new Map<string, FrameBoxesPayload>()
const FRAME_BOX_CACHE_LIMIT = 400
let frameBoxSeq = 0

export function getFrameBoxesCached(
  videoId: string,
  frameIdx: number,
  signal?: AbortSignal,
): Promise<FrameBoxesPayload> {
  if (frameIdx < 0) return Promise.reject(new Error("frameIdx must be >= 0"))
  const key = `${videoId}:${frameIdx}`
  const cached = frameBoxCache.get(key)
  if (cached) return Promise.resolve(cached)
  const seq = ++frameBoxSeq
  return request<FrameBoxesPayload>(
    `/api/videos/${encodeURIComponent(videoId)}/frames/${frameIdx}/boxes`,
    { signal },
  ).then(data => {
    if (signal?.aborted || frameBoxSeq !== seq) return data
    if (frameBoxCache.size >= FRAME_BOX_CACHE_LIMIT) {
      frameBoxCache.delete(frameBoxCache.keys().next().value as string)
    }
    frameBoxCache.set(key, data)
    return data
  })
}

export function clearFrameBoxCache(videoId?: string): void {
  if (!videoId) {
    frameBoxCache.clear()
    return
  }
  const prefix = `${videoId}:`
  for (const key of frameBoxCache.keys()) {
    if (key.startsWith(prefix)) frameBoxCache.delete(key)
  }
}

export function getTracks(videoId: string, signal?: AbortSignal): Promise<TracksPayload> {
  return request<TracksPayload>(`/api/videos/${encodeURIComponent(videoId)}/tracks`, { signal })
}

export function searchByImage(
  videoId: string,
  file: File,
  filters: SearchFilters = {},
  topK = 20,
): Promise<{ results: SearchHit[] }> {
  const body = new FormData()
  body.append("file", file)
  body.append("top_k", String(topK))
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined) body.append(key, String(value))
  }
  return request(`/api/videos/${encodeURIComponent(videoId)}/search/image`, {
    method: "POST",
    body,
  })
}

export function searchByText(
  videoId: string,
  query: string,
  filters: SearchFilters = {},
  topK = 20,
  signal?: AbortSignal,
): Promise<{ results: SearchHit[] }> {
  return request(`/api/videos/${encodeURIComponent(videoId)}/search/text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, top_k: topK, ...filters }),
    signal,
  })
}
