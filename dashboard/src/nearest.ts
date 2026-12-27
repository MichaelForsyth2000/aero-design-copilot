export type Spot = { x: number; y: number }

/** Which spot is closest to the pointer, or -1 if none is within reach. */
export function nearest(spots: Spot[], pointer: Spot, reach: number): number {
  let best = -1
  let shortest = reach
  spots.forEach((spot, index) => {
    const gap = Math.hypot(spot.x - pointer.x, spot.y - pointer.y)
    if (gap <= shortest) {
      best = index
      shortest = gap
    }
  })
  return best
}
