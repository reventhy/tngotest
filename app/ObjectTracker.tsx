'use client'

import { useEffect, useRef, useState, useCallback } from 'react'

// ─── Types ───────────────────────────────────────────────────────────────────
interface Detection {
  bbox: [number, number, number, number]
  class: string
  score: number
}

type ModelState = 'idle' | 'loading' | 'ready' | 'error'
type AppScreen = 'home' | 'scanning' | 'qr'

// ─── Colour map ───────────────────────────────────────────────────────────────
const CLASS_COLORS: Record<string, string> = {
  person: '#38bdf8',
  bicycle: '#a78bfa',
  motorcycle: '#a78bfa',
  car: '#f472b6',
  truck: '#f472b6',
  bus: '#f472b6',
  dog: '#fb923c',
  cat: '#fb923c',
  default: '#4ade80',
}
function colorFor(cls: string) {
  return CLASS_COLORS[cls] ?? CLASS_COLORS.default
}

// ─── Direction hint ───────────────────────────────────────────────────────────
function directionHint(
  cx: number, cy: number,
  vw: number, vh: number
): string {
  const dx = cx - vw / 2
  const dy = cy - vh / 2
  const dist = Math.round(Math.sqrt(dx * dx + dy * dy) / 12)
  if (Math.abs(dx) < vw * 0.12 && Math.abs(dy) < vh * 0.12) return `Đúng hướng ~${dist}m`
  if (Math.abs(dy) > Math.abs(dx)) return dy < 0 ? `Đi thẳng ~${dist}m` : `Đi lùi ~${dist}m`
  return dx < 0 ? `Rẽ trái ~${dist}m` : `Rẽ phải ~${dist}m`
}

// ─── Draw one frame ───────────────────────────────────────────────────────────
function drawFrame(
  ctx: CanvasRenderingContext2D,
  preds: Detection[],
  vw: number, vh: number
): Detection | null {
  ctx.clearRect(0, 0, vw, vh)

  let nearest: Detection | null = null
  let maxArea = 0
  for (const p of preds) {
    const area = p.bbox[2] * p.bbox[3]
    if (area > maxArea) { maxArea = area; nearest = p }
  }

  // Draw all non-nearest boxes first
  for (const p of preds) {
    if (p === nearest) continue
    const [x, y, w, h] = p.bbox
    ctx.save()
    ctx.strokeStyle = 'rgba(255,255,255,0.35)'
    ctx.lineWidth = 1
    ctx.strokeRect(x, y, w, h)
    const label = `${p.class} ${Math.round(p.score * 100)}%`
    ctx.font = '11px system-ui'
    const tw = ctx.measureText(label).width
    ctx.fillStyle = 'rgba(0,0,0,0.5)'
    ctx.fillRect(x, y - 18, tw + 8, 18)
    ctx.fillStyle = 'rgba(255,255,255,0.8)'
    ctx.fillText(label, x + 4, y - 4)
    ctx.restore()
  }

  // Draw nearest box with accented corners
  if (nearest) {
    const [x, y, w, h] = nearest.bbox
    const color = colorFor(nearest.class)

    // Guide line from center
    ctx.save()
    ctx.strokeStyle = 'rgba(255,255,255,0.2)'
    ctx.lineWidth = 1
    ctx.setLineDash([5, 5])
    ctx.beginPath()
    ctx.moveTo(vw / 2, vh / 2)
    ctx.lineTo(x + w / 2, y + h / 2)
    ctx.stroke()
    ctx.restore()

    // Glow rect
    ctx.save()
    ctx.strokeStyle = color
    ctx.lineWidth = 2
    ctx.shadowColor = color
    ctx.shadowBlur = 12
    ctx.strokeRect(x, y, w, h)
    ctx.restore()

    // Corner marks
    const cs = Math.min(22, w * 0.25, h * 0.25)
    ctx.save()
    ctx.strokeStyle = color
    ctx.lineWidth = 3
    const corners: [number, number, number, number][] = [
      [x, y, cs, cs],
      [x + w - cs, y, cs, cs],
      [x, y + h - cs, cs, cs],
      [x + w - cs, y + h - cs, cs, cs],
    ]
    for (const [cx2, cy2, cw, ch] of corners) {
      ctx.strokeRect(cx2, cy2, cw, ch)
    }
    ctx.restore()

    // Label
    const label = `${nearest.class} ${Math.round(nearest.score * 100)}%`
    ctx.save()
    ctx.font = '500 13px system-ui'
    const tw = ctx.measureText(label).width
    ctx.fillStyle = color
    ctx.fillRect(x, y - 22, tw + 12, 22)
    ctx.fillStyle = '#000'
    ctx.fillText(label, x + 6, y - 6)
    ctx.restore()

    // Crosshair at center
    const ccx = x + w / 2, ccy = y + h / 2
    ctx.save()
    ctx.strokeStyle = color
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(ccx - 10, ccy); ctx.lineTo(ccx + 10, ccy)
    ctx.moveTo(ccx, ccy - 10); ctx.lineTo(ccx, ccy + 10)
    ctx.stroke()
    ctx.restore()
  }

  return nearest
}

// ─── Main component ───────────────────────────────────────────────────────────
export default function ObjectTracker() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const modelRef = useRef<any>(null)
  const rafRef = useRef<number>(0)
  const streamRef = useRef<MediaStream | null>(null)
  const activeRef = useRef(false)
  const fpsLastRef = useRef(0)
  const fpsCountRef = useRef(0)

  const [screen, setScreen] = useState<AppScreen>('home')
  const [modelState, setModelState] = useState<ModelState>('idle')
  const [detecting, setDetecting] = useState(false)
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment')
  const [nearest, setNearest] = useState<Detection | null>(null)
  const [objCount, setObjCount] = useState(0)
  const [fps, setFps] = useState(0)
  const [direction, setDirection] = useState('')

  // Load TF + COCO-SSD from CDN (no npm install needed — avoids bundle size issues)
  useEffect(() => {
    setModelState('loading')
    const tfScript = document.createElement('script')
    tfScript.src = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.17.0/dist/tf.min.js'
    tfScript.onload = () => {
      const cocoScript = document.createElement('script')
      cocoScript.src = 'https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js'
      cocoScript.onload = async () => {
        try {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          const m = await (window as any).cocoSsd.load({ base: 'mobilenet_v2' })
          modelRef.current = m
          setModelState('ready')
        } catch {
          setModelState('error')
        }
      }
      cocoScript.onerror = () => setModelState('error')
      document.head.appendChild(cocoScript)
    }
    tfScript.onerror = () => setModelState('error')
    document.head.appendChild(tfScript)

    return () => { stopAll() }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const stopAll = useCallback(() => {
    activeRef.current = false
    cancelAnimationFrame(rafRef.current)
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop())
      streamRef.current = null
    }
    setDetecting(false)
  }, [])

  const startCamera = useCallback(async (mode: 'environment' | 'user' = facingMode) => {
    stopAll()
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: mode, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      })
      streamRef.current = s
      const video = videoRef.current!
      video.srcObject = s
      await video.play()
      const canvas = canvasRef.current!
      canvas.width = video.videoWidth || 640
      canvas.height = video.videoHeight || 480
      activeRef.current = true
      setDetecting(true)
      fpsLastRef.current = performance.now()
      fpsCountRef.current = 0
      loop()
    } catch (e) {
      console.error(e)
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [facingMode])

  const loop = useCallback(async () => {
    if (!activeRef.current) return
    const video = videoRef.current
    const canvas = canvasRef.current
    const model = modelRef.current
    if (!video || !canvas || !model || video.readyState < 2) {
      rafRef.current = requestAnimationFrame(loop)
      return
    }

    // FPS
    fpsCountRef.current++
    const now = performance.now()
    if (now - fpsLastRef.current > 1000) {
      setFps(Math.round(fpsCountRef.current * 1000 / (now - fpsLastRef.current)))
      fpsCountRef.current = 0
      fpsLastRef.current = now
    }

    const preds: Detection[] = await model.detect(video)
    const ctx = canvas.getContext('2d')!
    const near = drawFrame(ctx, preds, canvas.width, canvas.height)

    setObjCount(preds.length)
    setNearest(near)
    if (near) {
      const [x, y, w, h] = near.bbox
      setDirection(directionHint(x + w / 2, y + h / 2, canvas.width, canvas.height))
    } else {
      setDirection('')
    }

    rafRef.current = requestAnimationFrame(loop)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const flipCamera = useCallback(() => {
    const next = facingMode === 'environment' ? 'user' : 'environment'
    setFacingMode(next)
    if (detecting) startCamera(next)
  }, [facingMode, detecting, startCamera])

  const handleStartScan = () => {
    setScreen('scanning')
    startCamera()
  }

  const handleStop = () => {
    stopAll()
    setScreen('home')
  }

  // ─── SCREENS ─────────────────────────────────────────────────────────────

  if (screen === 'home') {
    return (
      <div style={styles.screen}>
        <div style={styles.homeTopbar}>
          <span style={styles.homeTitle}>Object Tracker</span>
          <span style={styles.homeSubtitle}>Realtime · Client-side · No server</span>
        </div>

        <div style={styles.homeBody}>
          <div style={styles.card}>
            <div style={styles.cardIcon}>📷</div>
            <div style={styles.cardLabel}>Quét tìm vật thể</div>
            <div style={styles.cardDesc}>Camera theo dõi + nhận diện realtime bằng COCO-SSD</div>
            <button
              style={{ ...styles.primaryBtn, opacity: modelState === 'loading' ? 0.5 : 1 }}
              onClick={handleStartScan}
              disabled={modelState !== 'ready'}
            >
              {modelState === 'loading' ? 'Đang tải model...' :
               modelState === 'error'   ? 'Lỗi tải model' :
               'Bắt đầu quét'}
            </button>
          </div>

          <div style={styles.card}>
            <div style={styles.cardIcon}>🔲</div>
            <div style={styles.cardLabel}>Quét QR / Barcode</div>
            <div style={styles.cardDesc}>Nhận diện mã QR từ camera — coming soon</div>
            <button style={{ ...styles.primaryBtn, background: '#222' }} disabled>Coming soon</button>
          </div>
        </div>

        <div style={styles.modelBadge}>
          {modelState === 'loading' && <><span style={styles.dot('amber')} />Đang tải model...</>}
          {modelState === 'ready'   && <><span style={styles.dot('green')} />COCO-SSD ready — 80 classes</>}
          {modelState === 'error'   && <><span style={styles.dot('red')}   />Lỗi tải model</>}
          {modelState === 'idle'    && <><span style={styles.dot('gray')}  />Chưa khởi động</>}
        </div>
      </div>
    )
  }

  // ─── SCANNING SCREEN ──────────────────────────────────────────────────────
  return (
    <div style={styles.screen}>
      {/* Topbar */}
      <div style={styles.scanTopbar}>
        <button style={styles.backBtn} onClick={handleStop}>‹</button>
        <span style={styles.scanTitle}>
          {detecting ? 'Đang theo dõi vật thể gần nhất' : 'Camera tắt'}
        </span>
        <button style={styles.flipBtn} onClick={flipCamera}>⇄</button>
      </div>

      {/* Camera viewport */}
      <div style={styles.cameraWrap}>
        <video
          ref={videoRef}
          style={{
            ...styles.video,
            transform: facingMode === 'user' ? 'scaleX(-1)' : 'none',
          }}
          autoPlay playsInline muted
        />
        <canvas
          ref={canvasRef}
          style={{
            ...styles.canvas,
            transform: facingMode === 'user' ? 'scaleX(-1)' : 'none',
          }}
        />

        {/* Live badge */}
        {detecting && (
          <div style={styles.liveBadge}>
            <span style={styles.liveDot} />
            LIVE · {fps} FPS
          </div>
        )}

        {/* Direction hint */}
        {nearest && direction && (
          <div style={styles.dirBadge}>
            ↑ {direction}
          </div>
        )}

        {/* Object count pills */}
        {detecting && objCount > 0 && (
          <div style={styles.countBadge}>
            {objCount} vật thể
          </div>
        )}
      </div>

      {/* Info panel */}
      <div style={styles.infoPanel}>
        <div style={styles.statsRow}>
          <div style={styles.statCard}>
            <div style={styles.statLabel}>Vật thể gần nhất</div>
            <div style={styles.statVal}>{nearest?.class ?? '—'}</div>
          </div>
          <div style={styles.statCard}>
            <div style={styles.statLabel}>Confidence</div>
            <div style={styles.statVal}>
              {nearest ? `${Math.round(nearest.score * 100)}%` : '—'}
            </div>
          </div>
          <div style={styles.statCard}>
            <div style={styles.statLabel}>Phát hiện</div>
            <div style={styles.statVal}>{objCount}</div>
          </div>
        </div>

        <button
          style={styles.primaryBtn}
          onClick={() => detecting ? stopAll() : startCamera()}
        >
          {detecting ? 'Dừng camera' : 'Bật lại camera'}
        </button>
        <div style={styles.secondaryLink} onClick={handleStop}>← Về trang chủ</div>
      </div>
    </div>
  )
}

// ─── Styles ───────────────────────────────────────────────────────────────────
const styles = {
  screen: {
    display: 'flex' as const,
    flexDirection: 'column' as const,
    height: '100dvh',
    background: '#000',
    color: '#fff',
    fontFamily: 'system-ui, -apple-system, sans-serif',
    overflow: 'hidden',
  },
  homeTopbar: {
    padding: '52px 20px 16px',
    borderBottom: '0.5px solid rgba(255,255,255,0.1)',
  },
  homeTitle: { display: 'block', fontSize: 22, fontWeight: 600, letterSpacing: '-0.02em' },
  homeSubtitle: { display: 'block', fontSize: 13, color: 'rgba(255,255,255,0.5)', marginTop: 2 },
  homeBody: {
    flex: 1,
    overflowY: 'auto' as const,
    padding: '20px 16px',
    display: 'flex',
    flexDirection: 'column' as const,
    gap: 12,
  },
  card: {
    background: 'rgba(255,255,255,0.05)',
    borderRadius: 16,
    border: '0.5px solid rgba(255,255,255,0.1)',
    padding: '20px 16px',
  },
  cardIcon: { fontSize: 28, marginBottom: 8 },
  cardLabel: { fontSize: 16, fontWeight: 600, marginBottom: 4 },
  cardDesc: { fontSize: 13, color: 'rgba(255,255,255,0.5)', marginBottom: 16, lineHeight: 1.5 },
  primaryBtn: {
    display: 'block',
    width: '100%',
    padding: '14px 0',
    borderRadius: 12,
    border: 'none',
    background: '#fff',
    color: '#000',
    fontSize: 15,
    fontWeight: 600,
    cursor: 'pointer',
  },
  modelBadge: {
    display: 'flex',
    alignItems: 'center',
    gap: 6,
    justifyContent: 'center',
    padding: '12px 0 max(12px, env(safe-area-inset-bottom))',
    fontSize: 12,
    color: 'rgba(255,255,255,0.4)',
  },
  dot: (color: string) => ({
    display: 'inline-block',
    width: 7, height: 7, borderRadius: 4,
    background: color === 'green' ? '#4ade80' : color === 'amber' ? '#fbbf24' : color === 'red' ? '#f87171' : '#555',
  }),
  // ── Scan screen ──
  scanTopbar: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    padding: 'max(52px, env(safe-area-inset-top)) 16px 12px',
    background: 'rgba(0,0,0,0.6)',
    backdropFilter: 'blur(8px)',
    zIndex: 10,
  },
  backBtn: {
    background: 'none', border: 'none', color: '#fff',
    fontSize: 28, cursor: 'pointer', padding: '0 8px 0 0', lineHeight: 1,
  },
  flipBtn: {
    background: 'rgba(255,255,255,0.1)', border: 'none', color: '#fff',
    fontSize: 18, cursor: 'pointer', padding: '6px 10px', borderRadius: 8,
  },
  scanTitle: { fontSize: 13, fontWeight: 500, flex: 1, textAlign: 'center' as const },
  cameraWrap: {
    position: 'relative' as const,
    flex: 1,
    overflow: 'hidden',
    background: '#111',
  },
  video: {
    position: 'absolute' as const,
    inset: 0, width: '100%', height: '100%',
    objectFit: 'cover' as const,
  },
  canvas: {
    position: 'absolute' as const,
    inset: 0, width: '100%', height: '100%',
    objectFit: 'cover' as const,
  },
  liveBadge: {
    position: 'absolute' as const,
    top: 12, left: 12,
    display: 'flex', alignItems: 'center', gap: 6,
    background: 'rgba(0,0,0,0.6)',
    border: '0.5px solid rgba(255,255,255,0.15)',
    backdropFilter: 'blur(4px)',
    color: '#fff', fontSize: 11, fontWeight: 600,
    padding: '5px 10px', borderRadius: 20,
    letterSpacing: '0.06em',
    textTransform: 'uppercase' as const,
    zIndex: 5,
  },
  liveDot: {
    display: 'inline-block', width: 7, height: 7, borderRadius: 4,
    background: '#4ade80',
    animation: 'pulse 1.2s infinite',
  },
  dirBadge: {
    position: 'absolute' as const,
    bottom: 16, left: '50%', transform: 'translateX(-50%)',
    background: 'rgba(255,255,255,0.92)',
    color: '#000', fontSize: 14, fontWeight: 600,
    padding: '8px 20px', borderRadius: 24,
    whiteSpace: 'nowrap' as const,
    zIndex: 5,
  },
  countBadge: {
    position: 'absolute' as const,
    top: 12, right: 12,
    background: 'rgba(0,0,0,0.6)',
    border: '0.5px solid rgba(255,255,255,0.15)',
    color: '#fff', fontSize: 11, fontWeight: 600,
    padding: '5px 10px', borderRadius: 20,
    zIndex: 5,
  },
  infoPanel: {
    background: '#0a0a0a',
    borderTop: '0.5px solid rgba(255,255,255,0.08)',
    padding: '16px 16px max(16px, env(safe-area-inset-bottom))',
  },
  statsRow: {
    display: 'flex', gap: 8, marginBottom: 14,
  },
  statCard: {
    flex: 1,
    background: 'rgba(255,255,255,0.05)',
    borderRadius: 10, padding: '10px 10px',
    border: '0.5px solid rgba(255,255,255,0.07)',
  },
  statLabel: { fontSize: 10, color: 'rgba(255,255,255,0.4)', textTransform: 'uppercase' as const, letterSpacing: '0.05em', marginBottom: 4 },
  statVal: { fontSize: 18, fontWeight: 600 },
  secondaryLink: {
    textAlign: 'center' as const,
    marginTop: 10,
    fontSize: 13,
    color: 'rgba(255,255,255,0.4)',
    cursor: 'pointer',
  },
}
