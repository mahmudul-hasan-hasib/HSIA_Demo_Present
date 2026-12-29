import { useCallback, useEffect, useRef, useState } from "react"
import {
  getPeople,
  getStatus,
  getTracks,
  type Person,
  type TrackSeries,
  type VideoJob,
} from "../api"

export const PEOPLE_PARAMS = {
  sort_by: "dwell" as const,
  min_dwell_sec: 0,
  limit: 2000,
  include_bbox_timeline: false,
}
const POLL_MS = 1800

const peopleCache = new Map<string, { total: number; people: Person[] }>()
const trackCache = new Map<string, TrackSeries[]>()

export function clearPeopleCache(videoId?: string): void {
  if (!videoId) {
    peopleCache.clear()
    return
  }
  peopleCache.delete(videoId)
}

function normalizePeople(data: unknown): { total: number; people: Person[] } {
  const value = data as { total?: unknown; people?: unknown } | null
  const people = Array.isArray(value?.people) ? (value.people as Person[]) : []
  const total = typeof value?.total === "number" ? value.total : people.length
  return { total, people }
}

export function useVideoData(
  videoId: string,
  onTerminal?: (status: "completed" | "failed") => void,
) {
  const [currentJob, setCurrentJob] = useState<VideoJob | null>(null)
  const [people, setPeople] = useState<Person[]>([])
  const [galleryTotal, setGalleryTotal] = useState(0)
  const [trackSeries, setTrackSeries] = useState<TrackSeries[]>([])
  const [apiError, setApiError] = useState("")
  const seqRef = useRef(0)
  const abortRef = useRef<AbortController | null>(null)
  const inFlightRef = useRef(false)
  const terminalRef = useRef(onTerminal)
  terminalRef.current = onTerminal

  const poll = useCallback(async (vid: string) => {
    if (inFlightRef.current) return
    inFlightRef.current = true
    const seq = ++seqRef.current
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    try {
      const status = await getStatus(vid, controller.signal)
      if (controller.signal.aborted || seq !== seqRef.current) return
      if (status.active_video_id && status.active_video_id !== vid) return
      setCurrentJob(status)
      setApiError("")
      const isIndexed = status.status === "processing" || status.status === "completed"
      const [peopleResult, tracksResult] = await Promise.allSettled([
        getPeople(vid, PEOPLE_PARAMS, controller.signal),
        isIndexed ? getTracks(vid, controller.signal) : Promise.resolve(null),
      ])
      if (controller.signal.aborted || seq !== seqRef.current) return

      if (peopleResult.status === "fulfilled") {
        const peopleData = normalizePeople(peopleResult.value)
        peopleCache.set(vid, peopleData)
        setPeople(peopleData.people)
        setGalleryTotal(peopleData.total)
      } else {
        const cached = peopleCache.get(vid)
        if (cached) {
          setPeople(cached.people)
          setGalleryTotal(cached.total)
        } else {
          setPeople([])
          setGalleryTotal(0)
        }
      }

      if (
        tracksResult.status === "fulfilled" &&
        tracksResult.value &&
        (tracksResult.value.tracks.length > 0 || status.status === "completed")
      ) {
        const nextTracks = tracksResult.value.tracks
        trackCache.set(vid, nextTracks)
        setTrackSeries(nextTracks)
      }

      if (peopleResult.status === "rejected" || tracksResult.status === "rejected") {
        const err = peopleResult.status === "rejected"
          ? peopleResult.reason
          : tracksResult.status === "rejected" ? tracksResult.reason : null
        // Non-blocking: show banner but keep already-loaded frames/tracks/people.
        setApiError(err instanceof Error ? err.message : "Could not load video data")
      }

      if (status.status === "completed" || status.status === "failed") {
        terminalRef.current?.(status.status)
      }
    } catch (err) {
      if (!controller.signal.aborted && seq === seqRef.current) {
        setApiError(err instanceof Error ? err.message : "Could not load video")
      }
    } finally {
      inFlightRef.current = false
    }
  }, [])

  useEffect(() => {
    abortRef.current?.abort()
    seqRef.current += 1
    inFlightRef.current = false
    setCurrentJob(null)
    setApiError("")
    const cached = peopleCache.get(videoId)
    setPeople(cached?.people ?? [])
    setGalleryTotal(cached?.total ?? 0)
    setTrackSeries(trackCache.get(videoId) ?? [])
    if (!videoId) return
    void poll(videoId)
  }, [videoId, poll])

  useEffect(() => {
    if (!videoId || !currentJob || (currentJob.status !== "queued" && currentJob.status !== "processing")) return
    const timer = window.setInterval(() => void poll(videoId), POLL_MS)
    return () => window.clearInterval(timer)
  }, [videoId, currentJob?.status, poll])

  useEffect(() => () => {
    abortRef.current?.abort()
  }, [])

  return {
    currentJob,
    people,
    galleryTotal,
    trackSeries,
    apiError,
    refresh: () => { if (videoId) void poll(videoId) },
  }
}
