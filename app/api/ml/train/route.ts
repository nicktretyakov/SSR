import { type NextRequest, NextResponse } from "next/server"
import { getModelManager } from "@/lib/ml/model-manager"

export const runtime = "nodejs"

export async function POST(request: NextRequest) {
  try {
    const body = await request.json()
    const { epochs = 10, batchSize = 32 } = body

    const manager = getModelManager()

    // Generate synthetic training data
    const trainingData = Array.from({ length: batchSize }, () => ({
      inputs: Array.from({ length: 20 }, () => Math.random()),
      targets: Array.from({ length: 100 }, () => Math.random()),
    }))

    const lossHistory = await manager.trainModel(trainingData, epochs)

    return NextResponse.json({
      success: true,
      lossHistory,
      finalLoss: lossHistory[lossHistory.length - 1],
      epochs,
      batchSize,
    })
  } catch (error) {
    console.error("Training error:", error)
    return NextResponse.json({ error: error instanceof Error ? error.message : "Training failed" }, { status: 500 })
  }
}
