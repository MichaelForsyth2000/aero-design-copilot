// Everything the public page can ask about a car design. The Python version is car_model.py

import { SIZES, type AirflowGrid, type Car, type Recorded, type Size, type Sizes, type Start } from '../api'
import { Curve, type CurveSettings } from './curve'
import type { Shapes } from './network'
import { makeRandom } from './random'
import { check, slantAngle, volume } from './shape'

/** The contents of model/car.json, written by scripts/export_car_model.py */
export type CarFile = {
  cars: Record<Size | 'run' | 'slant_angle' | 'cd' | 'cl', number[]>
  training: number[][]
  curves: Record<'cd' | 'cl', CurveSettings>
  familiarity: { middle: number[]; spread: number[]; limit: number }
  limits: Start['limits']
  exact_limits: Start['limits']
  range_check: Start['range_check']
  pressure_error: number | null
  airflow: { cars: number[]; steps: number; grid: AirflowGrid }
  network: Shapes
  recorded: Recorded[]
}

const NEIGHBOURS = 5
const inOrder = (sizes: Sizes) => SIZES.map((size) => sizes[size])
const fromOrder = (values: ArrayLike<number>) =>
  Object.fromEntries(SIZES.map((size, i) => [size, values[i]])) as Sizes

/** The eight measurements the curves were trained on. */
const measure = (sizes: Sizes) => [
  ...inOrder(sizes), Math.hypot(sizes.slant_length, sizes.slant_height), slantAngle(sizes),
]

export class CarModel {
  readonly cars: Car[]
  private readonly scaled: number[][]
  private readonly curves: Partial<Record<'cd' | 'cl', Curve>> = {}

  constructor(private readonly file: CarFile) {
    this.cars = file.cars.run.map((_, i) =>
      Object.fromEntries(Object.entries(file.cars).map(([name, values]) => [name, values[i]])),
    ) as Car[]
    this.scaled = this.cars.map((car) => this.scale(car))
  }

  private curve(target: 'cd' | 'cl') {
    return (this.curves[target] ??= new Curve(
      this.file.curves[target], this.file.training, this.file.cars[target],
    ))
  }

  private scale(sizes: Sizes) {
    const { middle, spread } = this.file.familiarity
    return inOrder(sizes).map((value, i) => (value - middle[i]) / spread[i])
  }

  private distances(sizes: Sizes) {
    const here = this.scale(sizes)
    return this.scaled.map((car) => Math.hypot(...car.map((value, i) => value - here[i])))
  }

  /** Whether hardly any simulated car is close to this shape. */
  private unusual(distances: number[]) {
    const { limit } = this.file.familiarity
    return distances.filter((distance) => distance <= limit).length < NEIGHBOURS
  }

  predict(sizes: Sizes) {
    check(sizes)
    const row = measure(sizes)
    const [cd, ...cdRange] = this.curve('cd').predict(row)
    const [cl, ...clRange] = this.curve('cl').predict(row)
    const distances = this.distances(sizes)
    return {
      cd, cl, cd_range: cdRange, cl_range: clRange,
      unusual: this.unusual(distances),
      slant_angle: slantAngle(sizes),
      closest_car: this.cars[distances.indexOf(Math.min(...distances))].run,
    }
  }

  insideLimits(sizes: Sizes, slack = 1) {
    return SIZES.every((size) => {
      const { min, max } = this.file.exact_limits[size]
      return sizes[size] >= min - slack && sizes[size] <= max + slack
    })
  }

  /** The lowest-drag car found with at least as much space inside as this one. */
  improve(sizes: Sizes) {
    check(sizes)
    const limits = SIZES.map((size) => this.file.exact_limits[size])
    const start = inOrder(sizes).map((value, i) => Math.min(Math.max(value, limits[i].min), limits[i].max))
    const least = volume(fromOrder(start))
    const drag = this.curve('cd')
    // The top of the range, not the prediction, so it is not drawn to places where the model is guessing
    const cost = (values: Float64Array, beat: number) => {
      const design = fromOrder(values)
      const missing = Math.max(1 - volume(design) / least, 0)
      // Breaking a rule costs more than any drag it could save
      const rules = 10 * missing + Number(missing > 0) + Number(this.unusual(this.distances(design)))
      if (rules > beat) return Infinity
      return rules + drag.highEnd(measure(design), beat - rules)
    }
    const found = fromOrder(evolve(cost, limits, start))
    return { sizes: found, before: this.predict(sizes).cd, after: this.predict(found).cd }
  }
}

/**
 * Differential evolution, the same method SciPy uses: a crowd of designs, where each is challenged
 * by a mix of the best design and the difference between two others, and the better one stays.
 * `cost` may give up and return Infinity once it knows the answer is above `beat`.
 */
export function evolve(
  cost: (values: Float64Array, beat: number) => number,
  limits: { min: number; max: number }[],
  start: number[],
  { crowd = 120, rounds = 150, close = 1e-6 } = {},
) {
  const random = makeRandom(0)
  const place = (shares: Float64Array) => shares.map((share, i) => limits[i].min + share * (limits[i].max - limits[i].min))
  // Spread the crowd evenly along every size, each in its own random order
  const designs = Array.from({ length: crowd }, () => new Float64Array(limits.length))
  limits.forEach((_, i) => {
    const order = designs.map((_, row) => row)
    for (let row = crowd - 1; row > 0; row--) {
      const other = Math.floor(random() * (row + 1))
      ;[order[row], order[other]] = [order[other], order[row]]
    }
    designs.forEach((design, row) => (design[i] = (order[row] + random()) / crowd))
  })
  designs[0].set(start.map((value, i) => (value - limits[i].min) / (limits[i].max - limits[i].min)))
  const costs = designs.map((design) => cost(place(design), Infinity))

  for (let round = 0; round < rounds; round++) {
    const best = designs[costs.indexOf(Math.min(...costs))].slice()
    const push = 0.5 + random() / 2
    const before = designs.map((design) => design.slice())
    for (let row = 0; row < crowd; row++) {
      const a = before[Math.floor(random() * crowd)]
      const b = before[Math.floor(random() * crowd)]
      const always = Math.floor(random() * limits.length)
      const challenger = before[row].map((value, i) => {
        if (i !== always && random() > 0.7) return value
        const mixed = best[i] + push * (a[i] - b[i])
        return mixed >= 0 && mixed <= 1 ? mixed : random()
      })
      const price = cost(place(challenger), costs[row])
      if (price <= costs[row]) {
        designs[row] = challenger
        costs[row] = price
      }
    }
    const mean = costs.reduce((sum, value) => sum + value, 0) / crowd
    const spread = Math.sqrt(costs.reduce((sum, value) => sum + (value - mean) ** 2, 0) / crowd)
    if (spread <= close * Math.abs(mean)) break
  }
  return place(designs[costs.indexOf(Math.min(...costs))])
}
