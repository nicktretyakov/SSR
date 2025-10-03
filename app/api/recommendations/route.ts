import { type NextRequest, NextResponse } from "next/server"
import { getModelManager } from "@/lib/ml/model-manager"
import {
  generateMockUserFeatures,
  prepareFeatures,
  processOutput,
  generateMockItems,
} from "@/lib/ml/recommendation-model"

export const runtime = "nodejs"

export async function GET(request: NextRequest) {
  const startTime = Date.now()

  try {
    // Parse query parameters
    const searchParams = request.nextUrl.searchParams
    const userIdParam = searchParams.get("userId")
    const kParam = searchParams.get("k")
    const thresholdParam = searchParams.get("threshold")

    if (!userIdParam) {
      return NextResponse.json({ error: "Missing userId parameter" }, { status: 400 })
    }

    const userId = Number.parseInt(userIdParam, 10)
    const k = kParam ? Number.parseInt(kParam, 10) : 10
    const threshold = thresholdParam ? Number.parseFloat(thresholdParam) : 0.5

    if (isNaN(userId)) {
      return NextResponse.json({ error: "Invalid userId parameter" }, { status: 400 })
    }

    const manager = getModelManager()
    const cache = manager.getCache()

    // Check cache first
    let itemIds = cache.get(userId)

    if (!itemIds) {
      // Cache miss - generate recommendations
      const userFeatures = generateMockUserFeatures(userId)
      const normalizedFeatures = prepareFeatures(userFeatures)

      const model = manager.getModel()
      const scores = model.forward(normalizedFeatures)

      itemIds = processOutput(scores, k, threshold)

      // Store in cache
      cache.set(userId, itemIds)
    }

    // Generate item details
    const items = generateMockItems(itemIds)

    // Update metrics
    const responseTime = Date.now() - startTime
    manager.updateMetrics(responseTime)

    return NextResponse.json({
      userId,
      items,
      metadata: {
        responseTime,
        cached: itemIds !== null,
        timestamp: new Date().toISOString(),
      },
    })
  } catch (error) {
    console.error("Recommendation error:", error)
    return NextResponse.json({ error: "Internal server error" }, { status: 500 })
  }
}
