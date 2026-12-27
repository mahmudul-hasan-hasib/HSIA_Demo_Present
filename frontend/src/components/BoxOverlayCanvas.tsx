import { useEffect, useRef, type RefObject } from "react"
import type { TrackSeries } from "../api"

export type DrawableBox = {
  global_id: number
  display_label: string
  visit_number: number
  dwell_sec: number
  confidence: number
  bbox: [number, number, number, number]
}

type Props = {
  videoRef: RefObject<HTMLVideoElement | null>
  containerRef: RefObject<HTMLDivElement | null>
  tracks: TrackSeries[]
  enabled: boolean
  selectedId: number | null
  onVisibleChange?: (boxes: DrawableBox[]) => void
}

type FrameCallbackVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    callback: (now: number, metadata: { mediaTime: number }) => void,
  ) => number
  cancelVideoFrameCallback?: (handle: number) => void
}

const pad = (v: number) => String(Math.floor(v)).padStart(2, "0")
const short = (v: number) => `${pad(Math.floor(v / 60))}:${pad(Math.floor(v) % 60)}`

function lerpBox(series: TrackSeries, t: number): DrawableBox | null {
  const frames = series.keyframes
  if (!frames.length) return null
  let lo = 0
  let hi = frames.length - 1
  if (t < frames[0].timestamp - 0.6 || t > frames[hi].timestamp + 0.6) return null
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (frames[mid].timestamp < t) lo = mid + 1
    else hi = mid
  }
  const next = frames[lo]
  const prev = lo > 0 ? frames[lo - 1] : null
  if (!prev) {
    return {
      global_id: series.global_id,
      display_label: series.display_label,
      visit_number: series.visit_number,
      dwell_sec: next.dwell_sec,
      confidence: next.confidence,
      bbox: [...next.bbox],
    }
  }
  const span = next.timestamp - prev.timestamp
  const ratio = span > 1e-6 ? Math.max(0, Math.min(1, (t - prev.timestamp) / span)) : 0
  return {
    global_id: series.global_id,
    display_label: series.display_label,
    visit_number: series.visit_number,
    dwell_sec: prev.dwell_sec + (next.dwell_sec - prev.dwell_sec) * ratio,
    confidence: prev.confidence + (next.confidence - prev.confidence) * ratio,
    bbox: [
      prev.bbox[0] + (next.bbox[0] - prev.bbox[0]) * ratio,
      prev.bbox[1] + (next.bbox[1] - prev.bbox[1]) * ratio,
      prev.bbox[2] + (next.bbox[2] - prev.bbox[2]) * ratio,
      prev.bbox[3] + (next.bbox[3] - prev.bbox[3]) * ratio,
    ],
  }
}

export default function BoxOverlayCanvas({
  videoRef,
  containerRef,
  tracks,
  enabled,
  selectedId,
  onVisibleChange,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const tracksRef = useRef(tracks)
  const selectedRef = useRef(selectedId)
  const enabledRef = useRef(enabled)
  const onVisibleRef = useRef(onVisibleChange)
  const lastSignatureRef = useRef("")
  const lastNotifyRef = useRef(0)

  tracksRef.current = tracks
  selectedRef.current = selectedId
  enabledRef.current = enabled
  onVisibleRef.current = onVisibleChange

  useEffect(() => {
    const canvas = canvasRef.current
    const container = containerRef.current
    const video = videoRef.current as FrameCallbackVideo | null
    if (!canvas || !container || !video) return
    const ctx = canvas.getContext("2d")
    if (!ctx) return

    let rafId = 0
    let frameCbId = 0
    let disposed = false

    const draw = () => {
      if (disposed) return
      const dpr = Math.max(1, window.devicePixelRatio || 1)
      const cw = container.clientWidth
      const ch = container.clientHeight
      if (cw <= 0 || ch <= 0) return
      const targetW = Math.round(cw * dpr)
      const targetH = Math.round(ch * dpr)
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW
        canvas.height = targetH
      }
      canvas.style.width = `${cw}px`
      canvas.style.height = `${ch}px`
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, cw, ch)
      if (!enabledRef.current) {
        if (lastSignatureRef.current !== "") {
          lastSignatureRef.current = ""
          onVisibleRef.current?.([])
        }
        return
      }

      const vw = video.videoWidth || cw
      const vh = video.videoHeight || ch
      const scale = Math.min(cw / vw, ch / vh)
      const dw = vw * scale
      const dh = vh * scale
      const ox = (cw - dw) / 2
      const oy = (ch - dh) / 2
      const t = video.currentTime
      const visible: DrawableBox[] = []

      for (const series of tracksRef.current) {
        const box = lerpBox(series, t)
        if (!box) continue
        visible.push(box)
        const x = ox + box.bbox[0] / vw * dw
        const y = oy + box.bbox[1] / vh * dh
        const w = (box.bbox[2] - box.bbox[0]) / vw * dw
        const h = (box.bbox[3] - box.bbox[1]) / vh * dh
        const active = selectedRef.current === box.global_id

        ctx.save()
        ctx.strokeStyle = active ? "#f59e0b" : "#22d3ee"
        ctx.fillStyle = active ? "rgba(245, 158, 11, 0.12)" : "rgba(34, 211, 238, 0.10)"
        ctx.lineWidth = active ? 2.5 : 2
        if (active) {
          ctx.shadowColor = "rgba(245, 158, 11, 0.55)"
          ctx.shadowBlur = 12
        }
        ctx.fillRect(x, y, w, h)
        ctx.strokeRect(x, y, w, h)
        ctx.shadowBlur = 0

        const label = `${box.display_label || `Person #${String(box.global_id).padStart(3, "0")}`} • Visit ${box.visit_number} • ${short(box.dwell_sec)}`
        ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
        const textW = Math.min(240, ctx.measureText(label).width)
        const pillW = textW + 12
        const pillH = 18
        const pillX = Math.max(0, Math.min(cw - pillW, x))
        const pillY = y >= pillH + 2 ? y - pillH - 2 : y + 2
        ctx.fillStyle = active ? "#f59e0b" : "#22d3ee"
        ctx.fillRect(pillX, pillY, pillW, pillH)
        ctx.fillStyle = "#07151e"
        ctx.fillText(label, pillX + 6, pillY + 13, textW)
        ctx.restore()
      }

      const signature = visible
        .map(b => `${b.global_id}:${Math.floor(b.dwell_sec * 2)}`)
        .sort()
        .join(",")
      const now = performance.now()
      if (signature !== lastSignatureRef.current && now - lastNotifyRef.current > 250) {
        lastSignatureRef.current = signature
        lastNotifyRef.current = now
        onVisibleRef.current?.(visible)
      }
    }

    const schedule = () => {
      if (disposed) return
      if (typeof video.requestVideoFrameCallback === "function") {
        frameCbId = video.requestVideoFrameCallback(() => {
          draw()
          schedule()
        })
      } else {
        rafId = requestAnimationFrame(() => {
          draw()
          schedule()
        })
      }
    }

    const observer = new ResizeObserver(() => draw())
    observer.observe(container)
    video.addEventListener("seeked", draw)
    video.addEventListener("loadeddata", draw)
    video.addEventListener("resize", draw)
    schedule()
    draw()

    return () => {
      disposed = true
      observer.disconnect()
      video.removeEventListener("seeked", draw)
      video.removeEventListener("loadeddata", draw)
      video.removeEventListener("resize", draw)
      if (frameCbId && typeof video.cancelVideoFrameCallback === "function") {
        video.cancelVideoFrameCallback(frameCbId)
      }
      if (rafId) cancelAnimationFrame(rafId)
    }
  }, [containerRef, videoRef])

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 z-20"
    />
  )
}
