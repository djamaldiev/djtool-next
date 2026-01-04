// app/api/recognize/route.ts
import { NextResponse } from "next/server"

export const runtime = "nodejs"
export const dynamic = "force-dynamic"

const ENGINE = process.env.AI_ENGINE_URL || "http://127.0.0.1:8000"

export async function POST(req: Request) {
  try {
    const form = await req.formData()
    const file = form.get("file")

    if (!(file instanceof File)) {
      return NextResponse.json({ error: "Missing file" }, { status: 400 })
    }

    // Forward as multipart/form-data to ai-engine /recognize
    const fd = new FormData()
    fd.append("file", file, file.name)

    const res = await fetch(`${ENGINE}/recognize`, {
      method: "POST",
      body: fd,
      // IMPORTANT: do NOT set Content-Type manually for multipart
    })

    const text = await res.text()

    if (!res.ok) {
      console.error("[/api/recognize] engine error:", res.status, text)
      return NextResponse.json(
        { error: "engine error", status: res.status, details: text },
        { status: 500 }
      )
    }

    // ai-engine returns JSON
    return new NextResponse(text, {
      status: 200,
      headers: { "Content-Type": "application/json" },
    })
  } catch (e: any) {
    console.error("[/api/recognize] exception:", e?.message || e)
    return NextResponse.json(
      { error: "fetch failed", details: String(e?.message || e) },
      { status: 500 }
    )
  }
}