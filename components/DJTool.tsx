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

function fmt(s: number) {
  const m = Math.floor(s / 60)
  const r = Math.floor(s % 60)
  return `${m}:${String(r).padStart(2, "0")}`
}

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

  // IA states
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

  // IA calls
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
      const text = await res.text()
      if (!res.ok) throw new Error(text || `HTTP ${res.status}`)
      const data = JSON.parse(text)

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

      const text = await res.text()
      if (!res.ok) throw new Error(text || `HTTP ${res.status}`)
      const data = JSON.parse(text)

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

      const text = await res.text()
      if (!res.ok) throw new Error(text || `HTTP ${res.status}`)
      const data = JSON.parse(text)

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

  const confidencePct = aiResult ? Math.max(0, Math.min(1, aiResult.confidence)) : 0
  const focusOn = Boolean(active)

  return (
    <div className={`dj-root ${aiLoading ? "dj-isAnalyzing" : ""} ${focusOn ? "dj-focus" : ""}`}>
      {/* Background */}
      <div className="dj-bg" aria-hidden="true">
        <div className="dj-stars" />
        <div className="dj-streaks" />
        <div className="dj-blob dj-blob--v" />
        <div className="dj-blob dj-blob--c" />
        <div className="dj-blob dj-blob--p" />
        <div className="dj-vignette" />
        <div className="dj-grain" />
      </div>

      <div className="dj-shell">
        {/* HERO */}
        <header className="dj-hero">
          <div className="dj-topline dj-glass">
            <div className="dj-kicker">Status</div>
            <div className={`dj-status ${aiLoading ? "dj-pulse" : ""}`}>{status}</div>
          </div>

          <h1 className="dj-title">DJTool</h1>
          <p className="dj-subtitle">
            Search & play. Analyze & recommend. <span className="dj-subtle">Organique, dark, premium motion.</span>
          </p>

          <div className="dj-searchWrap">
            <input
              className="dj-search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search artist / title / subgenre…"
            />
            <div className="dj-searchHint">
              {q.length === 0 ? "Type to filter the library (visible on the left)." : `Results: ${filtered.length} (showing max 250)`}
            </div>
          </div>
        </header>

        {/* 3-COLUMN LAYOUT */}
        <main className="dj-grid3">
          {/* LEFT — LIBRARY (always visible) */}
          <section className="dj-panel dj-glass dj-lib">
            <div className="dj-panelHead">
              <div className="dj-panelTitle">Library</div>
              <div className="dj-panelMeta">{q.length ? "Filtered" : "Type to search"}</div>
            </div>

            {q.length === 0 ? (
              <div className="dj-empty">Start typing in the search bar.</div>
            ) : (
              <div className="dj-list">
                {filtered.slice(0, 250).map((t, i) => {
                  const isActive = (active?.audio_url && t.audio_url && String(active.audio_url) === String(t.audio_url)) || active?.id === t.id
                  return (
                    <div key={t.id ?? i} className={`dj-row ${isActive ? "is-active" : ""}`}>
                      <button className="dj-rowMain dj-glassHover" onClick={() => play(t)} disabled={!t.audio_url}>
                        <div className="dj-rowTop">
                          <div className="dj-rowName">
                            {safe(t.artist)} — {safe(t.title)}
                          </div>
                          <div className="dj-rowIcon">{t.audio_url ? "▶" : "—"}</div>
                        </div>
                        <div className="dj-rowMeta">
                          <span className="dj-pill">{safe(t.subgenre)}</span>
                          <span className="dj-dot" />
                          <span className="dj-pill">{safe(t.bpm)} BPM</span>
                        </div>
                      </button>

                      <button
                        className="dj-aiBtn dj-glassHover"
                        onClick={() => analyzeFromLibrary(t)}
                        disabled={!t.audio_url || aiLoading}
                        title="Analyze this track"
                      >
                        AI
                      </button>
                    </div>
                  )
                })}
                <div className="dj-footnote">(Showing first 250 results)</div>
              </div>
            )}
          </section>

          {/* CENTER — RESULT + RECOS */}
          <section className="dj-centerStack">
            {/* RESULT */}
            <div className="dj-panel dj-glass">
              <div className="dj-panelHead">
                <div className="dj-panelTitle">Result</div>
                <div className="dj-panelMeta">{aiResult ? "Ready" : "Run Analyze"}</div>
              </div>

              <div className="dj-result">
                {!aiResult ? (
                  <div className="dj-empty">Upload a track or click AI on a library item.</div>
                ) : (
                  <>
                    <div className="dj-resultGrid">
                      <div className="dj-resultLine">
                        <span className="dj-muted">Predicted</span>
                        <span className="dj-strong">{aiResult.predicted_subgenre}</span>
                      </div>

                      <div className="dj-resultLine">
                        <span className="dj-muted">Confidence</span>
                        <span className="dj-strong">{Math.round(confidencePct * 100)}%</span>
                      </div>

                      <div className="dj-resultLine">
                        <span className="dj-muted">Source</span>
                        <span className="dj-strong">{aiResult.seed_audio_url ? "Library" : "Upload"}</span>
                      </div>
                    </div>

                    <div className="dj-meter" aria-hidden="true">
                      <div className="dj-meterFill" style={{ width: `${confidencePct * 100}%` }} />
                    </div>

                    <div className="dj-small">
                      Tip: fais <span className="dj-chip">Get recos</span> pour remplir la liste.
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* RECOS */}
            <div className="dj-panel dj-glass">
              <div className="dj-panelHead">
                <div className="dj-panelTitle">Recommendations</div>
                <div className="dj-panelMeta">{recommendations.length ? `${recommendations.length}` : "—"}</div>
              </div>

              {recommendations.length === 0 ? (
                <div className="dj-empty">No recommendations yet.</div>
              ) : (
                <div className="dj-recos">
                  {recommendations.map((r, idx) => (
                    <button
                      key={idx}
                      className="dj-reco dj-glassHover"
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
                    >
                      <div className="dj-recoTop">
                        <div className="dj-recoName">
                          {safe(r.artist)} — {safe(r.title)}
                        </div>
                        <div className="dj-recoIcon">{r.audio_url ? "▶" : "—"}</div>
                      </div>
                      <div className="dj-recoMeta">
                        <span className="dj-pill">{safe(r.subgenre)}</span>
                        <span className="dj-dot" />
                        <span className="dj-pill">{safe(r.bpm)} BPM</span>
                        {typeof r.score === "number" ? (
                          <>
                            <span className="dj-dot" />
                            <span className="dj-pill">score {r.score.toFixed(3)}</span>
                          </>
                        ) : null}
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* RIGHT — ACTIONS (sticky) */}
          <aside className="dj-panel dj-glass dj-actionsSide">
            <div className="dj-panelHead">
              <div className="dj-panelTitle">Actions</div>
              <div className="dj-panelMeta">Engine on</div>
            </div>

            <div className="dj-actionsBox">
              <label className="dj-upload dj-glassHover">
                <input
                  type="file"
                  accept="audio/*"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                  style={{ display: "none" }}
                />
                <div className="dj-uploadTitle">{file ? "Change audio file" : "Upload audio file"}</div>
                <div className="dj-uploadMeta">{file ? file.name : "MP3, WAV, AIFF…"}</div>
              </label>

              <button className="dj-btn dj-glassHover" onClick={analyzeUpload} disabled={!file || aiLoading}>
                {aiLoading ? "Analyzing…" : "Analyze upload"}
              </button>

              <button className="dj-btn dj-btn--glow dj-glassHover" onClick={fetchRecommendations} disabled={!aiResult || recoLoading}>
                {recoLoading ? "Loading…" : "Get recos"}
              </button>

              <div className="dj-mini">
                <div className="dj-miniRow">
                  <span className="dj-muted">AI ready</span>
                  <span className="dj-strong">{aiResult ? "yes" : "no"}</span>
                </div>
                <div className="dj-miniRow">
                  <span className="dj-muted">Library</span>
                  <span className="dj-strong">{tracks.length}</span>
                </div>
              </div>
            </div>
          </aside>
        </main>
      </div>

      {/* PLAYER */}
      <div className="dj-player">
        <div className="dj-playerInner">
          <div className="dj-now">
            <div className="dj-nowTitle">
              {active ? `${safe(active.artist)} — ${safe(active.title)}` : "Select a track"}
            </div>
            <div className="dj-nowMeta">
              {active ? `${safe(active.subgenre)} · ${safe(active.bpm)} BPM` : "Search, then play or analyze."}
            </div>

            <div className="dj-scrub">
              <div className="dj-time">{fmt(current)}</div>
              <input
                className="dj-range"
                type="range"
                min={0}
                max={Math.max(0, duration)}
                step={0.1}
                value={Math.min(current, duration || 0)}
                onChange={(e) => seek(Number(e.target.value))}
                disabled={!active}
              />
              <div className="dj-time dj-time--r">{fmt(duration)}</div>
            </div>
          </div>

          <div className="dj-transport">
            <button className="dj-btn dj-glassHover" onClick={toggle} disabled={!active}>
              {isPlaying ? "Pause" : "Play"}
            </button>
            <button className="dj-btn dj-glassHover" onClick={stop} disabled={!active}>
              Stop
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}