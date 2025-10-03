import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Star } from "lucide-react"
import type { Item } from "@/lib/ml/recommendation-model"
import Image from "next/image"

interface RecommendationCardProps {
  item: Item
}

export function RecommendationCard({ item }: RecommendationCardProps) {
  return (
    <Card className="overflow-hidden hover:shadow-lg transition-shadow">
      <div className="relative h-48 w-full bg-muted">
        <Image src={item.imageUrl || "/placeholder.svg"} alt={item.name} fill className="object-cover" />
      </div>
      <CardHeader>
        <div className="flex items-start justify-between gap-2">
          <CardTitle className="text-lg">{item.name}</CardTitle>
          <Badge variant="secondary">{item.category}</Badge>
        </div>
        <CardDescription className="line-clamp-2">{item.description}</CardDescription>
      </CardHeader>
      <CardContent>
        <div className="flex items-center gap-1">
          <Star className="h-4 w-4 fill-yellow-400 text-yellow-400" />
          <span className="text-sm font-medium">{item.rating.toFixed(1)}</span>
          <span className="text-sm text-muted-foreground ml-1">rating</span>
        </div>
      </CardContent>
    </Card>
  )
}
