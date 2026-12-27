import type { AirflowGrid } from './api'

/** Air velocity (along the car, upwards) at every grid point, row by row from the road up. */
export type Airflow = { run: number; velocity: Float32Array; grid: AirflowGrid }

const LIFE = 50 // small steps in one streak's life
const STEP = 0.05 // seconds of simulated time per step
const MOVES = 4 // moves per step, so tight turns stay accurate
const HALF_WIDTH = 0.0016 // metres

/** Air velocity at one place, or undefined inside the car or off the slice. */
export function velocityAt({ velocity, grid }: Airflow, x: number, z: number) {
  const across = ((x - grid.left) / (grid.right - grid.left)) * (grid.columns - 1)
  const up = ((z - grid.bottom) / (grid.top - grid.bottom)) * (grid.rows - 1)
  const i = Math.floor(across)
  const j = Math.floor(up)
  if (!(i >= 0 && j >= 0 && i < grid.columns - 1 && j < grid.rows - 1)) return
  const a = across - i
  const b = up - j
  const at = (part: 0 | 1) => {
    const value = (row: number, column: number) => velocity[(row * grid.columns + column) * 2 + part]
    return (
      (1 - b) * ((1 - a) * value(j, i) + a * value(j, i + 1)) +
      b * ((1 - a) * value(j + 1, i) + a * value(j + 1, i + 1))
    )
  }
  const wind = [at(0), at(1)] as const
  return Number.isNaN(wind[0]) ? undefined : wind
}

/** The path of one drop of smoke. It stops early at the car or the edge of the slice. */
export function follow(air: Airflow, x: number, z: number): [number, number][] {
  const path: [number, number][] = [[x, z]]
  const seconds = STEP / MOVES
  for (let step = 1; step <= LIFE; step++) {
    for (let move = 0; move < MOVES; move++) {
      const here = velocityAt(air, x, z)
      const halfway = here && velocityAt(air, x + (here[0] * seconds) / 2, z + (here[1] * seconds) / 2)
      if (!halfway) return path
      x += halfway[0] * seconds
      z += halfway[1] * seconds
    }
    path.push([x, z])
  }
  return path
}

/**
 * Thin ribbons along many smoke paths. Every corner knows its age along the path (0 to 1)
 * and when its streak starts, so the graphics card can animate them without new data.
 */
export function buildStreaks(air: Airflow, count: number, random = Math.random) {
  const { left, right, bottom, top } = air.grid
  const position: number[] = []
  const age: number[] = []
  const start: number[] = []
  for (let streak = 0; streak < count; streak++) {
    // More start upstream, because the air carries them all towards the back
    const x = left + (right - left) * random() ** 1.6
    const path = follow(air, x, bottom + (top - bottom) * random())
    const begins = random()
    for (let i = 1; i < path.length; i++) {
      const [x0, z0] = path[i - 1]
      const [x1, z1] = path[i]
      const long = Math.hypot(x1 - x0, z1 - z0) || 1
      const dx = (-(z1 - z0) / long) * HALF_WIDTH
      const dz = ((x1 - x0) / long) * HALF_WIDTH
      const corners = [
        [x0 - dx, z0 - dz, i - 1], [x1 - dx, z1 - dz, i], [x1 + dx, z1 + dz, i],
        [x0 - dx, z0 - dz, i - 1], [x1 + dx, z1 + dz, i], [x0 + dx, z0 + dz, i - 1],
      ]
      for (const [cx, cz, step] of corners) {
        position.push(cx, cz, 0)
        age.push(step / LIFE)
        start.push(begins)
      }
    }
  }
  return {
    position: new Float32Array(position),
    age: new Float32Array(age),
    start: new Float32Array(start),
  }
}

// Same colours as scripts/animate_airflow.py: blue is still air, near white is full speed
const COLOURS = [[37, 125, 224], [169, 203, 243], [247, 250, 253]]

/** One coloured pixel per grid point, see-through inside the car. */
export function paintSpeed({ velocity, grid }: Airflow) {
  const pixels = new Uint8Array(grid.rows * grid.columns * 4)
  for (let i = 0; i < grid.rows * grid.columns; i++) {
    const speed = Math.hypot(velocity[2 * i], velocity[2 * i + 1])
    if (Number.isNaN(speed)) continue
    const place = Math.min(speed, 1) * 2
    const from = Math.min(Math.floor(place), 1)
    for (let c = 0; c < 3; c++) {
      pixels[4 * i + c] = COLOURS[from][c] + (COLOURS[from + 1][c] - COLOURS[from][c]) * (place - from)
    }
    pixels[4 * i + 3] = 255
  }
  return pixels
}
