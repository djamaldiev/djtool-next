"use client"

import React from "react"

type Track = {
  id?: string
  artist?: string | null
  title?: string | null
  bpm?: string | number | null
  subgenre?: string | null
  audio_url?: string | null
}

type AIResult = {
  predicted_subgenre: string
  confidence: number
  embedding?: number[]
  seed_audio_url?: string | null
}

type Reco = {
  artist: string
  title: string
  bpm?: number | string
  subgenre?: string
  audio_url?: string
  score?: number
}

const safe = (v: any, fb = "—") =>
  v === null || v === undefined || String(v).trim() === "" ? fb : String(v)

export default function DJTool({ url }: { url: string }) {
  const [tracks, setTracks] = React.useState<Track[]>([])
  const [status, setStatus] = React.useState("Loading…")
  const [query, setQuery] = React.useState("")
  const [active, setActive] = React.useState<Track | null>(null)

  // Player
  const audioRef = React.useRef<HTMLAudioElement | null>(null)
  const [isPlaying, setIsPlaying] = React.useState(false)
  const [duration, setDuration] = React.useState(0)
  const [current, setCurrent] = React.useState(0)

  // --- IA states ---
  const [file, setFile] = React.useState<File | null>(null)
  const [aiLoading, setAiLoading] = React.useState(false)
  const [aiResult, setAiResult] = React.useState<AIResult | null>(null)

  const [recoLoading, setRecoLoading] = React.useState(false)
  const [recommendations, setRecommendations] = React.useState<Reco[]>([])

  // Load JSON
  React.useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        setStatus("Loading tracks…")
        const res = await fetch(url, { cache: "no-store" })
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const data = (await res.json()) as Track[]
        if (cancelled) return
        setTracks(Array.isArray(data) ? data : [])
        setStatus(`Loaded ${Array.isArray(data) ? data.length : 0} tracks`)
      } catch (e: any) {
        if (cancelled) return
        setStatus(`Failed to load JSON: ${e?.message ?? "unknown error"}`)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [url])

  // Audio init
  React.useEffect(() => {
    const a = new Audio()
    a.preload = "metadata"
    a.crossOrigin = "anonymous"
    a.volume = 1
    audioRef.current = a

    const onPlay = () => setIsPlaying(true)
    const onPause = () => setIsPlaying(false)
    const onTime = () => setCurrent(a.currentTime || 0)
    const onMeta = () => setDuration(Number.isFinite(a.duration) ? a.duration : 0)
    const onEnded = () => setIsPlaying(false)

    const onError = () => {
      // @ts-ignore
      const code = a.error?.code
      setStatus(`Audio error (code ${code ?? "?"})`)
    }

    a.addEventListener("play", onPlay)
    a.addEventListener("pause", onPause)
    a.addEventListener("timeupdate", onTime)
    a.addEventListener("loadedmetadata", onMeta)
    a.addEventListener("ended", onEnded)
    a.addEventListener("error", onError)

    return () => {
      a.pause()
      a.src = ""
      a.load()
      a.removeEventListener("play", onPlay)
      a.removeEventListener("pause", onPause)
      a.removeEventListener("timeupdate", onTime)
      a.removeEventListener("loadedmetadata", onMeta)
      a.removeEventListener("ended", onEnded)
      a.removeEventListener("error", onError)
    }
  }, [])

  const play = async (t: Track) => {
    const a = audioRef.current
    if (!a) return
    const u = t.audio_url ? String(t.audio_url) : ""
    if (!u) {
      setStatus("No audio_url for this track")
      return
    }
    try {
      setActive(t)
      setCurrent(0)
      setDuration(0)
      a.pause()
      a.currentTime = 0
      a.src = u
      a.load()
      await a.play()
    } catch (e: any) {
      setStatus(`Play failed: ${e?.message ?? "unknown error"}`)
    }
  }

  const toggle = async () => {
    const a = audioRef.current
    if (!a || !active) return
    try {
      if (a.paused) await a.play()
      else a.pause()
    } catch (e: any) {
      setStatus(`Toggle failed: ${e?.message ?? "unknown error"}`)
    }
  }

  const stop = () => {
    const a = audioRef.current
    if (!a) return
    a.pause()
    a.currentTime = 0
    setIsPlaying(false)
    setCurrent(0)
  }

  const seek = (val: number) => {
    const a = audioRef.current
    if (!a) return
    a.currentTime = val
    setCurrent(val)
  }

  const fmt = (s: number) => {
    const m = Math.floor(s / 60)
    const r = Math.floor(s % 60)
    return `${m}:${String(r).padStart(2, "0")}`
  }

  // --- IA calls ---
  const analyzeUpload = async () => {
    if (!file) {
      setStatus("Choose an audio file first")
      return
    }
    try {
      setAiLoading(true)
      setRecommendations([])
      setAiResult(null)

      const fd = new FormData()
      fd.append("file", file)

      const res = await fetch("/api/recognize", { method: "POST", body: fd })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()

      setAiResult({
        predicted_subgenre: String(data.predicted_subgenre ?? "unknown"),
        confidence: Number(data.confidence ?? 0),
        embedding: Array.isArray(data.embedding) ? data.embedding : undefined,
        seed_audio_url: null,
      })
      setStatus("Analysis complete (upload)")
    } catch (e: any) {
      setStatus(`Analyze failed: ${e?.message ?? "unknown error"}`)
    } finally {
      setAiLoading(false)
    }
  }

  // Analyze from a library track
  const analyzeFromLibrary = async (t: Track) => {
    const seed = String(t.audio_url || "")
    if (!seed) {
      setStatus("This track has no audio_url")
      return
    }
    try {
      setAiLoading(true)
      setRecommendations([])
      setAiResult(null)

      const res = await fetch("/api/recognize_library", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: seed }),
      })

      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()

      setAiResult({
        predicted_subgenre: String(data.predicted_subgenre ?? "unknown"),
        confidence: Number(data.confidence ?? 0),
        embedding: Array.isArray(data.embedding) ? data.embedding : undefined,
        seed_audio_url: seed,
      })
      setStatus(`Analysis complete (library): ${safe(t.artist)} — ${safe(t.title)}`)
    } catch (e: any) {
      setStatus(`Analyze library failed: ${e?.message ?? "unknown error"}`)
    } finally {
      setAiLoading(false)
    }
  }

  const fetchRecommendations = async () => {
    if (!aiResult) {
      setStatus("Run Analyze first")
      return
    }
    try {
      setRecoLoading(true)

      const res = await fetch("/api/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          predicted_subgenre: aiResult.predicted_subgenre,
          embedding: aiResult.embedding ?? null,
          seed_audio_url: aiResult.seed_audio_url ?? null,
          k: 12,
        }),
      })

      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()

      setRecommendations(Array.isArray(data.recommendations) ? data.recommendations : [])
      setStatus("Recommendations ready")
    } catch (e: any) {
      setStatus(`Reco failed: ${e?.message ?? "unknown error"}`)
    } finally {
      setRecoLoading(false)
    }
  }

  const q = query.trim().toLowerCase()
  const filtered =
    q.length === 0
      ? []
      : tracks.filter((t) => {
          const hay = `${safe(t.artist, "")} ${safe(t.title, "")} ${safe(t.subgenre, "")}`.toLowerCase()
          return hay.includes(q)
        })

  return (
    <div
      className={`djtool ${aiLoading ? "is-analyzing" : ""}`}
      style={{ position: "relative", minHeight: "100vh", overflow: "hidden" }}
    >
      {/* Background */}
      <div className="djtool__glows">
        <div
          className="djtool__glow"
          style={{
            position: "absolute",
            top: -180,
            left: "50%",
            width: 540,
            height: 540,
            transform: "translateX(-50%)",
            borderRadius: 999,
            background: "rgba(168,85,247,0.25)",
            filter: "blur(120px)",
          }}
        />
        <div
          className="djtool__glow"
          style={{
            position: "absolute",
            top: 160,
            left: 40,
            width: 460,
            height: 460,
            borderRadius: 999,
            background: "rgba(34,211,238,0.18)",
            filter: "blur(120px)",
          }}
        />
        <div
          className="djtool__glow"
          style={{
            position: "absolute",
            bottom: -120,
            right: -120,
            width: 560,
            height: 560,
            borderRadius: 999,
            background: "rgba(249,115,22,0.14)",
            filter: "blur(140px)",
          }}
        />
        <div
          style={{
            position: "absolute",
            inset: 0,
            background:
              "linear-gradient(to bottom, rgba(0,0,0,0.15), rgba(0,0,0,0.6), rgba(0,0,0,0.9))",
          }}
        />
      </div>

      {/* Content */}
      <div style={{ position: "relative", maxWidth: 1100, margin: "0 auto", padding: "40px 24px 110px" }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 360px", gap: 18, alignItems: "start" }}>
          {/* Left */}
          <div>
            <div style={{ marginBottom: 18 }}>
              <div style={{ fontSize: 12, opacity: 0.7 }}>{status}</div>
              <h1 style={{ margin: "10px 0 0", fontSize: 40, letterSpacing: -0.5 }}>DJTool</h1>
              <p style={{ marginTop: 10, opacity: 0.75, maxWidth: 560 }}>
                Search, play, and explore your techno library — then we plug in recognition + recommendations.
              </p>
            </div>

            <div
              style={{
                borderRadius: 18,
                border: "1px solid rgba(255,255,255,0.10)",
                background: "rgba(255,255,255,0.06)",
                padding: 14,
                backdropFilter: "blur(14px)",
                marginBottom: 16,
              }}
            >
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search artist / title / subgenre…"
                style={{
                  width: "100%",
                  borderRadius: 14,
                  border: "1px solid rgba(255,255,255,0.10)",
                  background: "rgba(0,0,0,0.35)",
                  padding: "14px 14px",
                  color: "#f4f4f5",
                  outline: "none",
                }}
              />
            </div>

            {q.length === 0 && (
              <div style={{ padding: "10px 2px", opacity: 0.7 }}>Start typing to search your library…</div>
            )}

            <div
              style={{
                borderRadius: 18,
                border: "1px solid rgba(255,255,255,0.10)",
                background: "rgba(255,255,255,0.06)",
                backdropFilter: "blur(14px)",
                overflow: "hidden",
              }}
            >
              {filtered.slice(0, 200).map((t, i) => (
                <div key={t.id ?? i} style={{ display: "flex", gap: 10, borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                  <button
                    className="djbtn"
                    onClick={() => play(t)}
                    disabled={!t.audio_url}
                    style={{
                      flex: 1,
                      textAlign: "left",
                      padding: "16px 18px",
                      border: 0,
                      background: active?.id === t.id ? "rgba(255,255,255,0.06)" : "transparent",
                      color: "#f4f4f5",
                      cursor: t.audio_url ? "pointer" : "not-allowed",
                      opacity: t.audio_url ? 1 : 0.5,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", gap: 18 }}>
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 600, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                          {safe(t.artist)} — {safe(t.title)}
                        </div>
                        <div style={{ marginTop: 6, fontSize: 13, opacity: 0.65 }}>
                          {safe(t.subgenre)} · {safe(t.bpm)} BPM
                        </div>
                      </div>
                      <div style={{ flex: "0 0 auto", opacity: 0.9 }}>{t.audio_url ? "▶" : "—"}</div>
                    </div>
                  </button>

                  <button
                    className="djbtn"
                    onClick={() => analyzeFromLibrary(t)}
                    disabled={!t.audio_url || aiLoading}
                    title="Analyze this library track (no upload)"
                    style={{
                      width: 44,
                      margin: 10,
                      borderRadius: 12,
                      border: "1px solid rgba(255,255,255,0.12)",
                      background: "rgba(255,255,255,0.06)",
                      color: "#f4f4f5",
                      cursor: !t.audio_url || aiLoading ? "not-allowed" : "pointer",
                      opacity: !t.audio_url || aiLoading ? 0.5 : 1,
                    }}
                  >
                    AI
                  </button>
                </div>
              ))}
              {q.length > 0 && <div style={{ padding: "10px 18px", fontSize: 12, opacity: 0.55 }}>(Showing first 200 results)</div>}
            </div>
          </div>

          {/* Right */}
          <div
            style={{
              borderRadius: 18,
              border: "1px solid rgba(255,255,255,0.10)",
              background: "rgba(255,255,255,0.06)",
              backdropFilter: "blur(14px)",
              padding: 14,
              position: "sticky",
              top: 18,
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 10 }}>Analyze a track</div>

            {/* Upload (custom label => bouton visible partout) */}
            <label
              className="djbtn"
              style={{
                display: "block",
                marginTop: 10,
                borderRadius: 14,
                border: "1px dashed rgba(255,255,255,0.25)",
                padding: "14px",
                textAlign: "center",
                cursor: "pointer",
                background: "rgba(0,0,0,0.35)",
              }}
            >
              <input
                type="file"
                accept="audio/*"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                style={{ display: "none" }}
              />

              <div style={{ fontWeight: 600 }}>{file ? "Change audio file" : "Upload audio file"}</div>

              <div style={{ fontSize: 12, opacity: 0.7, marginTop: 6 }}>{file ? file.name : "MP3, WAV, AIFF…"}</div>
            </label>

            <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
              <button
                className="djbtn"
                onClick={analyzeUpload}
                disabled={!file || aiLoading}
                style={{
                  flex: 1,
                  borderRadius: 14,
                  border: "1px solid rgba(255,255,255,0.12)",
                  background: "rgba(255,255,255,0.06)",
                  color: "#f4f4f5",
                  padding: "10px 12px",
                  cursor: !file || aiLoading ? "not-allowed" : "pointer",
                  opacity: !file || aiLoading ? 0.5 : 1,
                }}
              >
                {aiLoading ? <span className="analyzing-pulse">Analyzing…</span> : "Analyze upload"}
              </button>

              <button
                className="djbtn"
                onClick={fetchRecommendations}
                disabled={!aiResult || recoLoading}
                style={{
                  flex: 1,
                  borderRadius: 14,
                  border: "1px solid rgba(255,255,255,0.12)",
                  background: "rgba(255,255,255,0.06)",
                  color: "#f4f4f5",
                  padding: "10px 12px",
                  cursor: !aiResult || recoLoading ? "not-allowed" : "pointer",
                  opacity: !aiResult || recoLoading ? 0.5 : 1,
                }}
              >
                {recoLoading ? <span className="analyzing-pulse">Loading…</span> : "Get recos"}
              </button>
            </div>

            <div style={{ marginTop: 12, fontSize: 12, opacity: 0.75 }}>
              {file ? `File: ${file.name}` : "No file selected"}
            </div>

            <div style={{ marginTop: 14, borderTop: "1px solid rgba(255,255,255,0.10)", paddingTop: 12 }}>
              <div style={{ fontWeight: 700, marginBottom: 8 }}>Result</div>

              {/* Pulse “Analyzing…” */}
              {aiLoading && (
                <div className="analyzing-pulse" style={{ fontSize: 13, opacity: 0.65 }}>
                  Analyzing…
                </div>
              )}

              {/* Reveal result */}
              {aiResult ? (
                <div className="result-reveal" style={{ fontSize: 13, lineHeight: 1.45, opacity: 0.85 }}>
                  <div>
                    <span style={{ opacity: 0.7 }}>Predicted:</span>{" "}
                    <span style={{ fontWeight: 700 }}>{aiResult.predicted_subgenre}</span>
                  </div>
                  <div>
                    <span style={{ opacity: 0.7 }}>Confidence:</span>{" "}
                    <span style={{ fontWeight: 700 }}>{Math.round(aiResult.confidence * 100)}%</span>
                  </div>
                  <div style={{ marginTop: 6, fontSize: 12, opacity: 0.7 }}>
                    seed_audio_url: {aiResult.seed_audio_url ? "yes" : "no"}
                  </div>
                </div>
              ) : (
                !aiLoading && <div style={{ fontSize: 13, opacity: 0.65 }}>Run an analysis first.</div>
              )}
            </div>

            <div style={{ marginTop: 14, borderTop: "1px solid rgba(255,255,255,0.10)", paddingTop: 12 }}>
              <div style={{ fontWeight: 700, marginBottom: 8 }}>Recommendations</div>
              {recommendations.length === 0 ? (
                <div style={{ fontSize: 13, opacity: 0.65 }}>No recommendations yet.</div>
              ) : (
                <div className="result-reveal" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {recommendations.map((r, idx) => (
                    <button
                      key={idx}
                      className="djbtn"
                      onClick={() =>
                        play({
                          artist: r.artist,
                          title: r.title,
                          bpm: r.bpm ?? null,
                          subgenre: r.subgenre ?? null,
                          audio_url: r.audio_url ?? null,
                          id: `reco-${idx}`,
                        })
                      }
                      disabled={!r.audio_url}
                      style={{
                        textAlign: "left",
                        borderRadius: 14,
                        border: "1px solid rgba(255,255,255,0.08)",
                        background: "rgba(0,0,0,0.25)",
                        padding: "10px 10px",
                        color: "#f4f4f5",
                        cursor: r.audio_url ? "pointer" : "not-allowed",
                        opacity: r.audio_url ? 1 : 0.5,
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", gap: 10 }}>
                        <div style={{ minWidth: 0 }}>
                          <div style={{ fontWeight: 700, fontSize: 13, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                            {safe(r.artist)} — {safe(r.title)}
                          </div>
                          <div style={{ marginTop: 4, fontSize: 12, opacity: 0.65 }}>
                            {safe(r.subgenre)} · {safe(r.bpm)} BPM{" "}
                            {typeof r.score === "number" ? `· score ${r.score.toFixed(3)}` : ""}
                          </div>
                        </div>

                        <div style={{ flex: "0 0 auto", opacity: 0.9 }}>{r.audio_url ? "▶" : "—"}</div>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Sticky Player */}
      <div
        style={{
          position: "fixed",
          left: 0,
          right: 0,
          bottom: 0,
          borderTop: "1px solid rgba(255,255,255,0.10)",
          background: "rgba(0,0,0,0.65)",
          backdropFilter: "blur(14px)",
          padding: "14px 18px",
        }}
      >
        <div style={{ maxWidth: 1100, margin: "0 auto", display: "flex", gap: 14, alignItems: "center" }}>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div className="fade-swap" style={{ fontWeight: 600, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
              {active ? `${safe(active.artist)} — ${safe(active.title)}` : "Select a track"}
            </div>
            <div style={{ fontSize: 13, opacity: 0.65 }}>
              {active ? `${safe(active.subgenre)} · ${safe(active.bpm)} BPM` : "Click a track to start playing"}
            </div>

            <div style={{ marginTop: 8, display: "flex", gap: 10, alignItems: "center" }}>
              <div style={{ width: 44, fontSize: 12, opacity: 0.65 }}>{fmt(current)}</div>
              <input
                type="range"
                min={0}
                max={Math.max(0, duration)}
                step={0.1}
                value={Math.min(current, duration || 0)}
                onChange={(e) => seek(Number(e.target.value))}
                disabled={!active}
                style={{ flex: 1 }}
              />
              <div style={{ width: 44, textAlign: "right", fontSize: 12, opacity: 0.65 }}>{fmt(duration)}</div>
            </div>
          </div>

          <button
            className="djbtn"
            onClick={toggle}
            disabled={!active}
            style={{
              borderRadius: 14,
              border: "1px solid rgba(255,255,255,0.12)",
              background: "rgba(255,255,255,0.06)",
              color: "#f4f4f5",
              padding: "10px 14px",
              cursor: active ? "pointer" : "not-allowed",
              opacity: active ? 1 : 0.5,
            }}
          >
            {isPlaying ? "Pause" : "Play"}
          </button>

          <button
            className="djbtn"
            onClick={stop}
            disabled={!active}
            style={{
              borderRadius: 14,
              border: "1px solid rgba(255,255,255,0.12)",
              background: "rgba(255,255,255,0.06)",
              color: "#f4f4f5",
              padding: "10px 14px",
              cursor: active ? "pointer" : "not-allowed",
              opacity: active ? 1 : 0.5,
            }}
          >
            Stop
          </button>
        </div>
      </div>
    </div>
  )
}