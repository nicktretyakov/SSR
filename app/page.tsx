"use client"

import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { RecommendationCard } from "@/components/recommendation-card"
import { MLDashboard } from "@/components/ml-dashboard"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Sparkles, Search } from "lucide-react"
import type { Item } from "@/lib/ml/recommendation-model"

export default function HomePage() {
  const [userId, setUserId] = useState("1")
  const [recommendations, setRecommendations] = useState<Item[]>([])
  const [loading, setLoading] = useState(false)
  const [metadata, setMetadata] = useState<any>(null)

  const fetchRecommendations = async () => {
    setLoading(true)
    try {
      const response = await fetch(`/api/recommendations?userId=${userId}&k=12`)
      const data = await response.json()
      setRecommendations(data.items)
      setMetadata(data.metadata)
    } catch (error) {
      console.error("Failed to fetch recommendations:", error)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-background">
      <div className="container mx-auto py-8 px-4">
        <div className="mb-8 text-center">
          <h1 className="text-4xl font-bold tracking-tight mb-2 flex items-center justify-center gap-2">
            <Sparkles className="h-8 w-8 text-primary" />
            ML Recommendation System
          </h1>
          <p className="text-muted-foreground text-lg">Powered by machine learning and intelligent caching</p>
        </div>

        <Tabs defaultValue="recommendations" className="space-y-6">
          <TabsList className="grid w-full max-w-md mx-auto grid-cols-2">
            <TabsTrigger value="recommendations">Recommendations</TabsTrigger>
            <TabsTrigger value="dashboard">ML Dashboard</TabsTrigger>
          </TabsList>

          <TabsContent value="recommendations" className="space-y-6">
            <Card className="max-w-2xl mx-auto">
              <CardHeader>
                <CardTitle>Get Personalized Recommendations</CardTitle>
                <CardDescription>Enter a user ID to see ML-powered product recommendations</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="flex gap-2">
                  <Input
                    type="number"
                    placeholder="User ID"
                    value={userId}
                    onChange={(e) => setUserId(e.target.value)}
                    className="flex-1"
                  />
                  <Button onClick={fetchRecommendations} disabled={loading}>
                    <Search className="mr-2 h-4 w-4" />
                    {loading ? "Loading..." : "Get Recommendations"}
                  </Button>
                </div>
                {metadata && (
                  <div className="mt-4 text-sm text-muted-foreground space-y-1">
                    <p>Response time: {metadata.responseTime}ms</p>
                    <p>Cached: {metadata.cached ? "Yes" : "No"}</p>
                    <p>Generated: {new Date(metadata.timestamp).toLocaleString()}</p>
                  </div>
                )}
              </CardContent>
            </Card>

            {recommendations.length > 0 && (
              <div>
                <h2 className="text-2xl font-bold mb-4">Recommendations for User {userId}</h2>
                <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-3">
                  {recommendations.map((item) => (
                    <RecommendationCard key={item.id} item={item} />
                  ))}
                </div>
              </div>
            )}
          </TabsContent>

          <TabsContent value="dashboard">
            <MLDashboard />
          </TabsContent>
        </Tabs>
      </div>
    </div>
  )
}
