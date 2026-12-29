export const ACTIVE_VIDEO_STORAGE_KEY = "vigilai.active_video_id"

export function readActiveVideoId(): string {
  try {
    const fromUrl = new URLSearchParams(window.location.search).get("video")
    if (fromUrl?.trim()) return fromUrl.trim()
    return localStorage.getItem(ACTIVE_VIDEO_STORAGE_KEY)?.trim() || ""
  } catch {
    return ""
  }
}

export function writeActiveVideoId(videoId: string): void {
  try {
    if (videoId) localStorage.setItem(ACTIVE_VIDEO_STORAGE_KEY, videoId)
    else localStorage.removeItem(ACTIVE_VIDEO_STORAGE_KEY)
    const url = new URL(window.location.href)
    if (videoId) url.searchParams.set("video", videoId)
    else url.searchParams.delete("video")
    const next = `${url.pathname}${url.search}${url.hash}`
    const current = `${window.location.pathname}${window.location.search}${window.location.hash}`
    if (next !== current) window.history.replaceState(null, "", next)
  } catch {
    return
  }
}

export function subscribeActiveVideoChange(onChange: (videoId: string) => void): () => void {
  const handler = () => onChange(readActiveVideoId())
  window.addEventListener("popstate", handler)
  return () => window.removeEventListener("popstate", handler)
}
