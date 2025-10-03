/**
 * ML Recommendation Model
 * Handles feature extraction, normalization, and recommendation generation
 */

export interface UserFeatures {
  userId: number
  features: number[]
  lastActivity?: Date
  preferenceVector: number[]
}

export interface Item {
  id: number
  name: string
  description: string
  category: string
  rating: number
  imageUrl?: string
  score?: number
}

export interface ModelMetrics {
  avgResponseTime: number
  lastRequest: number
  cacheHitRate: number
  totalRequests: number
}

/**
 * Simple recommendation model with feature normalization
 */
export class RecommendationModel {
  private weights: number[][]
  private inputSize: number
  private outputSize: number

  constructor(inputSize = 20, outputSize = 100) {
    this.inputSize = inputSize
    this.outputSize = outputSize
    // Initialize with small random weights
    this.weights = Array.from({ length: outputSize }, () =>
      Array.from({ length: inputSize }, () => Math.random() * 0.02 - 0.01),
    )
  }

  /**
   * Forward pass through the model
   */
  forward(features: number[]): number[] {
    const output: number[] = []

    for (let i = 0; i < this.outputSize; i++) {
      let sum = 0
      for (let j = 0; j < this.inputSize; j++) {
        sum += this.weights[i][j] * features[j]
      }
      // Apply tanh activation
      output.push(Math.tanh(sum))
    }

    return output
  }

  /**
   * Train the model with new data (simplified gradient descent)
   */
  train(inputs: number[], targets: number[], learningRate = 0.01): number {
    const predictions = this.forward(inputs)
    let totalLoss = 0

    // Calculate loss and update weights
    for (let i = 0; i < this.outputSize; i++) {
      const error = targets[i] - predictions[i]
      totalLoss += error * error

      // Update weights for this output
      for (let j = 0; j < this.inputSize; j++) {
        const gradient = -2 * error * inputs[j]
        this.weights[i][j] -= learningRate * gradient
      }
    }

    return totalLoss / this.outputSize
  }

  /**
   * Serialize model weights for storage
   */
  serialize(): string {
    return JSON.stringify({
      weights: this.weights,
      inputSize: this.inputSize,
      outputSize: this.outputSize,
    })
  }

  /**
   * Load model from serialized weights
   */
  static deserialize(data: string): RecommendationModel {
    const { weights, inputSize, outputSize } = JSON.parse(data)
    const model = new RecommendationModel(inputSize, outputSize)
    model.weights = weights
    return model
  }
}

/**
 * Prepare and normalize user features
 */
export function prepareFeatures(userFeatures: UserFeatures): number[] {
  let features = [...userFeatures.features]

  // Normalize features (z-score normalization)
  const mean = features.reduce((a, b) => a + b, 0) / features.length
  const variance = features.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / features.length
  const std = Math.sqrt(variance)

  features = features.map((f) => (f - mean) / Math.max(std, 1e-5))

  // Combine with preference vector
  features = [...features, ...userFeatures.preferenceVector]

  // Add noise for augmentation (small random perturbation)
  features = features.map((f) => f + (Math.random() * 0.02 - 0.01))

  return features
}

/**
 * Process model output to get top-k recommendations with threshold filtering
 */
export function processOutput(scores: number[], k = 10, threshold = 0.5): number[] {
  // Filter by threshold and create indexed array
  const indexedScores = scores.map((score, idx) => ({ idx, score })).filter((item) => item.score > threshold)

  // Sort by score descending
  indexedScores.sort((a, b) => b.score - a.score)

  // Return top-k item IDs
  return indexedScores.slice(0, k).map((item) => item.idx)
}

/**
 * Generate mock user features for demonstration
 */
export function generateMockUserFeatures(userId: number): UserFeatures {
  return {
    userId,
    features: Array.from({ length: 10 }, () => Math.random()),
    lastActivity: new Date(),
    preferenceVector: Array.from({ length: 10 }, () => Math.random()),
  }
}

/**
 * Generate mock items based on IDs
 */
export function generateMockItems(itemIds: number[]): Item[] {
  const categories = ["Electronics", "Books", "Clothing", "Home", "Sports"]

  return itemIds.map((id, idx) => ({
    id,
    name: `Recommended Item ${idx + 1}`,
    description: `High-quality product tailored to your preferences. Item ID: ${id}`,
    category: categories[idx % categories.length],
    rating: 3.5 + Math.random() * 1.5,
    imageUrl: `/placeholder.svg?height=200&width=200&query=product-${idx + 1}`,
  }))
}
