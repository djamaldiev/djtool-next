// app/api/recommend/route.ts
import { NextResponse } from "next/server"

export const runtime = "nodejs"
export const dynamic = "force-dynamic"

const ENGINE = process.env.AI_ENGINE_URL || "http://127.0.0.1:8000"

export async function POST(req: Request) {
  try {
    const payload = await req.json().catch(() => ({}))

    const res = await fetch(`${ENGINE}/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })

    const text = await res.text()

    if (!res.ok) {
      console.error("[/api/recommend] engine error:", res.status, text)
      return NextResponse.json(
        { error: "engine error", status: res.status, details: text },
        { status: 500 }
      )
    }

    return new NextResponse(text, {
      status: 200,
      headers: { "Content-Type": "application/json" },
    })
  } catch (e: any) {
    console.error("[/api/recommend] exception:", e?.message || e)
    return NextResponse.json(
      { error: "fetch failed", details: String(e?.message || e) },
      { status: 500 }
    )
  }
}