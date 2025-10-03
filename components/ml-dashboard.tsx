"use client"

import { useState, useEffect } from "react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Brain, TrendingUp, Database, Clock } from "lucide-react"
import type { ModelMetrics } from "@/lib/ml/recommendation-model"

interface CacheStats {
  size: number
  hits: number
  misses: number
  hitRate: number
}

export function MLDashboard() {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null)
  const [cacheStats, setCacheStats] = useState<CacheStats | null>(null)
  const [isTraining, setIsTraining] = useState(false)
  const [trainingResult, setTrainingResult] = useState<any>(null)

  const fetchMetrics = async () => {
    try {
      const response = await fetch("/api/ml/metrics")
      const data = await response.json()
      setMetrics(data.metrics)
      setCacheStats(data.cache)
    } catch (error) {
      console.error("Failed to fetch metrics:", error)
    }
  }

  const handleTrain = async () => {
    setIsTraining(true)
    setTrainingResult(null)

    try {
      const response = await fetch("/api/ml/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ epochs: 10, batchSize: 32 }),
      })
      const data = await response.json()
      setTrainingResult(data)
      // Refresh metrics after training
      await fetchMetrics()
    } catch (error) {
      console.error("Training failed:", error)
    } finally {
      setIsTraining(false)
    }
  }

  useEffect(() => {
    fetchMetrics()
    const interval = setInterval(fetchMetrics, 5000) // Refresh every 5s
    return () => clearInterval(interval)
  }, [])

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-3xl font-bold tracking-tight">ML Dashboard</h2>
          <p className="text-muted-foreground">Monitor your recommendation model performance</p>
        </div>
        <Button onClick={handleTrain} disabled={isTraining}>
          <Brain className="mr-2 h-4 w-4" />
          {isTraining ? "Training..." : "Train Model"}
        </Button>
      </div>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Total Requests</CardTitle>
            <TrendingUp className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{metrics?.totalRequests || 0}</div>
            <p className="text-xs text-muted-foreground">Lifetime recommendation requests</p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Avg Response Time</CardTitle>
            <Clock className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{metrics?.avgResponseTime.toFixed(2) || 0}ms</div>
            <p className="text-xs text-muted-foreground">Last: {metrics?.lastRequest.toFixed(2) || 0}ms</p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Cache Hit Rate</CardTitle>
            <Database className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{((metrics?.cacheHitRate || 0) * 100).toFixed(1)}%</div>
            <p className="text-xs text-muted-foreground">
              {cacheStats?.hits || 0} hits / {cacheStats?.misses || 0} misses
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Cache Size</CardTitle>
            <Brain className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{cacheStats?.size || 0}</div>
            <p className="text-xs text-muted-foreground">Cached recommendations</p>
          </CardContent>
        </Card>
      </div>

      {trainingResult && (
        <Card>
          <CardHeader>
            <CardTitle>Training Results</CardTitle>
            <CardDescription>Latest model training session</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium">Status:</span>
              <Badge variant="default">Success</Badge>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium">Epochs:</span>
              <span className="text-sm">{trainingResult.epochs}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium">Batch Size:</span>
              <span className="text-sm">{trainingResult.batchSize}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium">Final Loss:</span>
              <span className="text-sm font-mono">{trainingResult.finalLoss.toFixed(6)}</span>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
