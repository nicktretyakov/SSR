/**
 * In-memory cache for ML recommendations with TTL
 */

interface CacheEntry<T> {
  data: T
  timestamp: number
  ttl: number
}

export class ModelCache<K, V> {
  private cache: Map<string, CacheEntry<V>>
  private maxSize: number
  private defaultTTL: number
  private hits: number
  private misses: number

  constructor(maxSize = 1000, defaultTTL = 300000) {
    this.cache = new Map()
    this.maxSize = maxSize
    this.defaultTTL = defaultTTL // 5 minutes default
    this.hits = 0
    this.misses = 0
  }

  /**
   * Get value from cache
   */
  get(key: K): V | null {
    const keyStr = JSON.stringify(key)
    const entry = this.cache.get(keyStr)

    if (!entry) {
      this.misses++
      return null
    }

    // Check if expired
    if (Date.now() - entry.timestamp > entry.ttl) {
      this.cache.delete(keyStr)
      this.misses++
      return null
    }

    this.hits++
    return entry.data
  }

  /**
   * Set value in cache
   */
  set(key: K, value: V, ttl?: number): void {
    const keyStr = JSON.stringify(key)

    // Evict oldest entry if at max capacity
    if (this.cache.size >= this.maxSize && !this.cache.has(keyStr)) {
      const firstKey = this.cache.keys().next().value
      this.cache.delete(firstKey)
    }

    this.cache.set(keyStr, {
      data: value,
      timestamp: Date.now(),
      ttl: ttl || this.defaultTTL,
    })
  }

  /**
   * Clear all cache entries
   */
  clear(): void {
    this.cache.clear()
    this.hits = 0
    this.misses = 0
  }

  /**
   * Get cache statistics
   */
  getStats() {
    const total = this.hits + this.misses
    return {
      size: this.cache.size,
      hits: this.hits,
      misses: this.misses,
      hitRate: total > 0 ? this.hits / total : 0,
    }
  }

  /**
   * Remove expired entries
   */
  cleanup(): number {
    let removed = 0
    const now = Date.now()

    for (const [key, entry] of this.cache.entries()) {
      if (now - entry.timestamp > entry.ttl) {
        this.cache.delete(key)
        removed++
      }
    }

    return removed
  }
}
