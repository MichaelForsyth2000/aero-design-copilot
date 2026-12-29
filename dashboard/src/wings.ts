// The wings that scripts/export_wings.py saved, and small sums on their shapes

export type Grid = { x: number[][]; z: number[][] } // mm, one row per distance from the root
export const CHANGES = [
  'twist_inner', 'twist_outer', 'twist_tip', 'camber', 'rear_camber', 'rear_thickness',
] as const
export type Design = Record<(typeof CHANGES)[number], number>
export type WingKey = 'plain' | 'ai' | 'adjoint'
export type SearchKey = Exclude<WingKey, 'plain'>

export type FinishedWing = Grid & {
  name: string
  how: string
  design: Design
  drag: Record<string, number> // counts, for each simulation it was checked with
  pressure: number[][]
}
export type Step = Grid & {
  drag: number | null // null if its simulation never settled
  allowed: boolean // false if it bends the wing root more than the plain wing does
  design: Design
}
export type Wings = {
  half_span: number
  speed: number
  y: number[]
  wings: Record<WingKey, FinishedWing>
  searches: Record<SearchKey, { chosen_from: number; steps: Step[] }>
}

export async function getWings(signal: AbortSignal): Promise<Wings> {
  const reply = await fetch(`${import.meta.env.BASE_URL}wings.json`, { signal })
  if (!reply.ok) throw new Error('wings.json is missing, so run scripts/export_wings.py')
  return reply.json()
}

/** The lowest drag so far after each step, among wings that were allowed to win. */
export function bestSoFar(steps: Step[]): (number | undefined)[] {
  let best: number | undefined
  return steps.map(({ drag, allowed }) => {
    if (drag !== null && allowed) best = Math.min(best ?? drag, drag)
    return best
  })
}

export type Point = [number, number]

/** The outline of one slice, as fractions of the chord of a reference slice. */
export function outline(grid: Grid, reference: Grid, row: number): Point[] {
  const front = Math.min(...reference.x[row])
  const chord = Math.max(...reference.x[row]) - front
  return grid.x[row].map((x, i) => [(x - front) / chord, grid.z[row][i] / chord])
}

/** Pressure from the front edge (0) to the back (1), on the top and on the underside. */
export function pressureAlong(wing: FinishedWing, row: number): { top: Point[]; under: Point[] } {
  const front = Math.min(...wing.x[row])
  const chord = Math.max(...wing.x[row]) - front
  const points = wing.x[row].map((x, i): Point => [(x - front) / chord, wing.pressure[row][i]])
  // Each row goes from the back edge along the underside to the front, and home over the top
  const middle = (points.length - 1) / 2
  return { top: points.slice(middle), under: points.slice(0, middle + 1).reverse() }
}

/** The height of a line at one place, between its two nearest points. */
export function heightAt(line: Point[], place: number): number {
  const next = line.findIndex(([x]) => x >= place)
  if (next < 0) return line[line.length - 1][1]
  if (next === 0) return line[0][1]
  const [[x0, y0], [x1, y1]] = [line[next - 1], line[next]]
  return x1 === x0 ? y1 : y0 + ((place - x0) / (x1 - x0)) * (y1 - y0)
}
