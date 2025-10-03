/**
 * Global model manager singleton
 * Handles model lifecycle, training, and metrics
 */

import { RecommendationModel, type ModelMetrics } from "./recommendation-model"
import { ModelCache } from "./model-cache"

class ModelManager {
  private model: RecommendationModel
  private cache: ModelCache<number, number[]>
  private metrics: ModelMetrics
  private lastUpdate: number
  private isTraining: boolean

  constructor() {
    this.model = new RecommendationModel(20, 100)
    this.cache = new ModelCache(1000, 300000) // 5 min TTL
    this.metrics = {
      avgResponseTime: 0,
      lastRequest: 0,
      cacheHitRate: 0,
      totalRequests: 0,
    }
    this.lastUpdate = Date.now()
    this.isTraining = false
  }

  /**
   * Get the current model instance
   */
  getModel(): RecommendationModel {
    return this.model
  }

  /**
   * Get cache instance
   */
  getCache(): ModelCache<number, number[]> {
    return this.cache
  }

  /**
   * Update metrics after a request
   */
  updateMetrics(responseTime: number): void {
    this.metrics.totalRequests++
    this.metrics.lastRequest = responseTime

    // Calculate running average
    this.metrics.avgResponseTime =
      (this.metrics.avgResponseTime * (this.metrics.totalRequests - 1) + responseTime) / this.metrics.totalRequests

    // Update cache hit rate
    const cacheStats = this.cache.getStats()
    this.metrics.cacheHitRate = cacheStats.hitRate
  }

  /**
   * Get current metrics
   */
  getMetrics(): ModelMetrics {
    return { ...this.metrics }
  }

  /**
   * Train model with new data
   */
  async trainModel(trainingData: Array<{ inputs: number[]; targets: number[] }>, epochs = 10): Promise<number[]> {
    if (this.isTraining) {
      throw new Error("Model is already training")
    }

    this.isTraining = true
    const lossHistory: number[] = []

    try {
      for (let epoch = 0; epoch < epochs; epoch++) {
        let epochLoss = 0

        for (const { inputs, targets } of trainingData) {
          const loss = this.model.train(inputs, targets, 0.01)
          epochLoss += loss
        }

        lossHistory.push(epochLoss / trainingData.length)
      }

      this.lastUpdate = Date.now()
      // Clear cache after training
      this.cache.clear()
    } finally {
      this.isTraining = false
    }

    return lossHistory
  }

  /**
   * Check if model needs update
   */
  needsUpdate(intervalMs = 3600000): boolean {
    return Date.now() - this.lastUpdate > intervalMs
  }

  /**
   * Cleanup expired cache entries
   */
  cleanupCache(): number {
    return this.cache.cleanup()
  }
}

// Global singleton instance
let modelManager: ModelManager | null = null

export function getModelManager(): ModelManager {
  if (!modelManager) {
    modelManager = new ModelManager()
  }
  return modelManager
}
