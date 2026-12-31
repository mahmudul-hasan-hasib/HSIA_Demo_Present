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

export type CrossVideoTarget = {
  identity_id: number
  video_id: string
  identity_key: string
  person_index: number
  label: string
  identity_source: string
  appearance_count: number
  first_seen_sec: number
  last_seen_sec: number
  total_dwell_sec: number
  best_face_crop_url: string
  best_body_crop_url: string
  face_embedding_available: boolean
  body_embedding_available: boolean
  video_original_name: string
  video_status: string
}

export type CrossVideoSearchStatus = {
  search_id: number
  source_video_id: string
  source_identity_profile_id: number
  source_identity_key: string
  source_person_index: number
  source_fingerprint: string
  status: string
  stage: string
  progress_pct: number
  processed_videos: number
  total_videos: number
  top_k: number
  exclude_source_video: boolean
  min_confidence: number
  requested_target_video_ids: string[]
  resolved_target_video_ids: string[]
  video_availability: Array<{ video_id: string; status: string; reason?: string; original_name?: string }>
  is_partial: boolean
  candidate_count: number
  rejected_count: number
  ambiguous_rejected_count: number
  below_min_confidence_count: number
  compared_count: number
  cancel_requested: boolean
  error_message?: string | null
  duration_ms: number
  created_at?: string | null
  started_at?: string | null
  completed_at?: string | null
  updated_at?: string | null
}

export type CrossVideoCandidate = {
  candidate_id: number
  search_id: number
  video_id: string
  video_original_name: string
  video_status: string
  identity_profile_id: number
  identity_key: string
  person_index: number
  label: string
  identity_source: string
  rank: number
  method: string
  internal_confidence: number
  face_similarity?: number | null
  face_max_similarity?: number | null
  body_similarity?: number | null
  supporting_face_pairs: number
  face_prototypes_used: number
  retrieval_sources: string
  face_retrieval_rank?: number | null
  body_retrieval_rank?: number | null
  reason: string
  explanation: string
  warnings: string[]
  profile_fingerprint: string
  review_status: "unreviewed" | "confirmed" | "rejected"
  review_note: string
  reviewed_at?: string | null
  review_updated_at?: string | null
  best_face_crop_url: string
  best_body_crop_url: string
  first_seen_sec: number
  last_seen_sec: number
  total_dwell_sec: number
  appearance_count: number
  snapshot: Record<string, unknown>
}

export type CrossVideoSearchResults = {
  search: CrossVideoSearchStatus
  total: number
  total_before_review_filter: number
  limit: number
  offset: number
  video_counts: Array<{ video_id: string; video_original_name: string; candidate_count: number; top_internal_confidence: number }>
  candidates: CrossVideoCandidate[]
}

export type CrossVideoIndexStatus = {
  index_dir_name: string
  generation_id: string
  updated_at?: string | null
  indexed_video_count: number
  indexed_profile_count: number
  face_vectors: number
  body_vectors: number
  face_index_ntotal: number
  body_index_ntotal: number
  dirty_video_count: number
  dirty_video_ids: string[]
  is_synced: boolean
  rebuild_in_progress: boolean
  per_video: Record<string, { profile_count: number; face_primary_count: number; body_primary_count: number }>
}

export function listCrossVideoTargets(signal?: AbortSignal): Promise<CrossVideoTarget[]> {
  return request<CrossVideoTarget[]>("/api/cross-video/targets", { signal })
}

export function getCrossVideoIndexStatus(signal?: AbortSignal): Promise<CrossVideoIndexStatus> {
  return request<CrossVideoIndexStatus>("/api/cross-video/index/status", { signal })
}

export function rebuildCrossVideoIndex(): Promise<{ status: string; summary: Record<string, unknown>; index: CrossVideoIndexStatus }> {
  return request("/api/cross-video/index/rebuild", { method: "POST" })
}

export function createCrossVideoSearch(payload: {
  source_identity_id: number
  top_k?: number
  video_ids?: string[]
  exclude_source_video?: boolean
  min_confidence?: number
  settings?: Record<string, unknown>
}): Promise<CrossVideoSearchStatus> {
  return request<CrossVideoSearchStatus>("/api/cross-video/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  })
}

export function getCrossVideoSearch(searchId: number, signal?: AbortSignal): Promise<CrossVideoSearchStatus> {
  return request<CrossVideoSearchStatus>(`/api/cross-video/search/${searchId}`, { signal })
}

export function getCrossVideoSearchResults(
  searchId: number,
  params: { limit?: number; offset?: number; include_rejected?: boolean } = {},
  signal?: AbortSignal,
): Promise<CrossVideoSearchResults> {
  const q = new URLSearchParams()
  if (params.limit !== undefined) q.set("limit", String(params.limit))
  if (params.offset !== undefined) q.set("offset", String(params.offset))
  if (params.include_rejected !== undefined) q.set("include_rejected", String(params.include_rejected))
  const suffix = q.toString() ? `?${q.toString()}` : ""
  return request<CrossVideoSearchResults>(`/api/cross-video/search/${searchId}/results${suffix}`, { signal })
}

export function cancelCrossVideoSearch(searchId: number): Promise<CrossVideoSearchStatus> {
  return request<CrossVideoSearchStatus>(`/api/cross-video/search/${searchId}/cancel`, { method: "POST" })
}

export function getCrossVideoCandidateDetail(candidateId: number, signal?: AbortSignal): Promise<{
  candidate: CrossVideoCandidate
  search: CrossVideoSearchStatus | null
  source: Record<string, any>
  target: Record<string, any>
}> {
  return request(`/api/cross-video/candidates/${candidateId}`, { signal })
}

export function getIdentityCrossVideoCandidates(identityId: number, signal?: AbortSignal): Promise<{ identity_id: number; total: number; candidates: CrossVideoCandidate[] }> {
  return request(`/api/cross-video/identities/${identityId}/candidates`, { signal })
}

export function reviewCrossVideoCandidate(candidateId: number, payload: { review_status: "confirmed" | "rejected" | "unreviewed"; review_note?: string }): Promise<CrossVideoCandidate> {
  return request<CrossVideoCandidate>(`/api/cross-video/candidates/${candidateId}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  })
}
