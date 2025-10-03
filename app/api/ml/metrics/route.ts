import { NextResponse } from "next/server"
import { getModelManager } from "@/lib/ml/model-manager"

export const runtime = "nodejs"

export async function GET() {
  try {
    const manager = getModelManager()
    const metrics = manager.getMetrics()
    const cacheStats = manager.getCache().getStats()

    return NextResponse.json({
      metrics,
      cache: cacheStats,
      timestamp: new Date().toISOString(),
    })
  } catch (error) {
    console.error("Metrics error:", error)
    return NextResponse.json({ error: "Failed to fetch metrics" }, { status: 500 })
  }
}
