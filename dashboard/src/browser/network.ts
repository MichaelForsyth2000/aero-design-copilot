// The 3D network from src/aero_copilot/network.py, written out as plain sums.
// Python trained it. This only runs it, so it needs no machine learning library.

import type { Mesh } from './shape'

export type Shapes = Record<string, number[]>

const WIDTH = 128
const HEADS = 4
const PER_HEAD = WIDTH / HEADS
const GROUPS = 32
const BLOCKS = 5
const MIDDLE = 2 * WIDTH

export type Points = { values: Float32Array; weight: Float32Array; count: number } // six values each

/** The network's activation function, looked up in a table because it is used millions of times. */
const REACH = 8
const STEPS = 512 // per unit
const GELU = Float32Array.from({ length: 2 * REACH * STEPS + 2 }, (_, i) => {
  const x = i / STEPS - REACH
  // The error function to seven decimals (Abramowitz and Stegun, formula 7.1.26)
  const z = Math.abs(x) / Math.SQRT2
  const t = 1 / (1 + 0.3275911 * z)
  const series =
    t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
  const erf = 1 - series * Math.exp(-z * z)
  return (x * (1 + Math.sign(x) * erf)) / 2
})
function gelu(values: Float32Array) {
  for (let i = 0; i < values.length; i++) {
    const x = values[i]
    if (x >= REACH) continue
    if (x <= -REACH) values[i] = 0
    else {
      const place = (x + REACH) * STEPS
      const below = place | 0
      values[i] = GELU[below] + (GELU[below + 1] - GELU[below]) * (place - below)
    }
  }
}

/** One dense layer: every row of `rows` times the weights, plus the bias. */
function dense(rows: Float32Array, weight: Float32Array, bias: Float32Array | null, inputs: number) {
  const outputs = weight.length / inputs
  const count = rows.length / inputs
  const result = new Float32Array(count * outputs)
  // Four rows at a time keeps more of the numbers in the processor's own memory
  const whole = count - (count % 4)
  for (let r = 0; r < whole; r += 4) {
    const [a, b, c, d] = [r * inputs, (r + 1) * inputs, (r + 2) * inputs, (r + 3) * inputs]
    for (let o = 0; o < outputs; o++) {
      const w = o * inputs
      const start = bias ? bias[o] : 0
      let [s0, s1, s2, s3] = [start, start, start, start]
      for (let i = 0; i < inputs; i++) {
        const v = weight[w + i]
        s0 += rows[a + i] * v
        s1 += rows[b + i] * v
        s2 += rows[c + i] * v
        s3 += rows[d + i] * v
      }
      const at = r * outputs + o
      result[at] = s0
      result[at + outputs] = s1
      result[at + 2 * outputs] = s2
      result[at + 3 * outputs] = s3
    }
  }
  for (let r = whole; r < count; r++) {
    for (let o = 0; o < outputs; o++) {
      let sum = bias ? bias[o] : 0
      for (let i = 0; i < inputs; i++) sum += rows[r * inputs + i] * weight[o * inputs + i]
      result[r * outputs + o] = sum
    }
  }
  return result
}

/** Shift and stretch each row to an average of 0 and a spread of 1, then to the learned scale. */
function layerNorm(rows: Float32Array, weight: Float32Array, bias: Float32Array) {
  const result = new Float32Array(rows.length)
  for (let r = 0; r < rows.length; r += WIDTH) {
    let mean = 0
    for (let i = 0; i < WIDTH; i++) mean += rows[r + i]
    mean /= WIDTH
    let spread = 0
    for (let i = 0; i < WIDTH; i++) spread += (rows[r + i] - mean) ** 2
    const stretch = 1 / Math.sqrt(spread / WIDTH + 1e-5)
    for (let i = 0; i < WIDTH; i++) result[r + i] = (rows[r + i] - mean) * stretch * weight[i] + bias[i]
  }
  return result
}

/** Turn each row of `size` numbers into shares that add up to 1. */
function softmax(values: Float32Array, size: number) {
  for (let r = 0; r < values.length; r += size) {
    let most = -Infinity
    for (let i = 0; i < size; i++) most = Math.max(most, values[r + i])
    let total = 0
    for (let i = 0; i < size; i++) total += values[r + i] = Math.exp(values[r + i] - most)
    for (let i = 0; i < size; i++) values[r + i] /= total
  }
}

export class Network {
  private readonly parts: Record<string, Float32Array> = {}

  constructor(data: ArrayBuffer, shapes: Shapes) {
    let start = 0
    for (const [name, shape] of Object.entries(shapes)) {
      const size = shape.reduce((total, side) => total * side, 1)
      this.parts[name] = new Float32Array(data, start * 4, size)
      start += size
    }
  }

  private layer(name: string, rows: Float32Array, inputs: number) {
    return dense(rows, this.parts[`${name}.weight`], this.parts[`${name}.bias`] ?? null, inputs)
  }

  private norm(name: string, rows: Float32Array) {
    return layerNorm(rows, this.parts[`${name}.weight`], this.parts[`${name}.bias`])
  }

  /** Points join groups, the groups swap information, and the points read it back. */
  private attention(name: string, points: Float32Array, weight: Float32Array) {
    const count = weight.length
    const values = this.layer(`${name}.value`, points, WIDTH)
    const share = this.layer(`${name}.join`, values, PER_HEAD) // (points x heads, groups)
    softmax(share, GROUPS)

    const groups = new Float32Array(HEADS * GROUPS * PER_HEAD)
    const size = new Float32Array(HEADS * GROUPS)
    for (let p = 0; p < count; p++) {
      for (let h = 0; h < HEADS; h++) {
        const row = p * HEADS + h
        for (let g = 0; g < GROUPS; g++) {
          const given = share[row * GROUPS + g] * weight[p]
          const group = h * GROUPS + g
          size[group] += given
          for (let i = 0; i < PER_HEAD; i++) groups[group * PER_HEAD + i] += given * values[row * PER_HEAD + i]
        }
      }
    }
    for (let i = 0; i < groups.length; i++) groups[i] /= size[Math.floor(i / PER_HEAD)] + 1e-5

    const swapped = this.layer(`${name}.swap`, groups, PER_HEAD) // query, key and value side by side
    const answers = new Float32Array(groups.length)
    for (let h = 0; h < HEADS; h++) {
      const first = h * GROUPS
      const match = new Float32Array(GROUPS * GROUPS)
      for (let a = 0; a < GROUPS; a++) {
        for (let b = 0; b < GROUPS; b++) {
          let sum = 0
          for (let i = 0; i < PER_HEAD; i++) {
            sum += swapped[(first + a) * 3 * PER_HEAD + i] * swapped[(first + b) * 3 * PER_HEAD + PER_HEAD + i]
          }
          match[a * GROUPS + b] = sum / Math.sqrt(PER_HEAD)
        }
      }
      softmax(match, GROUPS)
      for (let a = 0; a < GROUPS; a++) {
        for (let b = 0; b < GROUPS; b++) {
          const much = match[a * GROUPS + b]
          for (let i = 0; i < PER_HEAD; i++) {
            answers[(first + a) * PER_HEAD + i] += much * swapped[(first + b) * 3 * PER_HEAD + 2 * PER_HEAD + i]
          }
        }
      }
    }

    const back = new Float32Array(points.length)
    for (let p = 0; p < count; p++) {
      for (let h = 0; h < HEADS; h++) {
        const row = p * HEADS + h
        for (let g = 0; g < GROUPS; g++) {
          const much = share[row * GROUPS + g]
          const group = (h * GROUPS + g) * PER_HEAD
          for (let i = 0; i < PER_HEAD; i++) back[row * PER_HEAD + i] += much * answers[group + i]
        }
      }
    }
    return this.layer(`${name}.out`, back, WIDTH)
  }

  /** Pressure at every point, and the drag and lift of the whole shape. */
  run({ values, weight, count }: Points) {
    const { parts } = this
    const scaled = values.map((value, i) => (value - parts['points.middle'][i % 6]) / parts['points.spread'][i % 6])
    let points = this.layer('enter.0', scaled, 6)
    gelu(points)
    points = this.layer('enter.2', points, MIDDLE)
    for (let block = 0; block < BLOCKS; block++) {
      const name = `blocks.${block}`
      const heard = this.attention(`${name}.attention`, this.norm(`${name}.before_attention`, points), weight)
      for (let i = 0; i < points.length; i++) points[i] += heard[i]
      const mixed = this.layer(`${name}.mix.0`, this.norm(`${name}.before_mix`, points), WIDTH)
      gelu(mixed)
      const out = this.layer(`${name}.mix.2`, mixed, MIDDLE)
      for (let i = 0; i < points.length; i++) points[i] += out[i]
    }

    const fields = this.layer('fields.1', this.norm('fields.0', points), WIDTH)
    const pressure = new Float32Array(count)
    for (let p = 0; p < count; p++) {
      pressure[p] = fields[p * 4] * parts['fields.spread'][0] + parts['fields.middle'][0]
    }

    const whole = new Float32Array(WIDTH)
    const total = weight.reduce((sum, value) => sum + value, 0)
    for (let i = 0; i < points.length; i++) {
      whole[i % WIDTH] += (points[i] * weight[Math.floor(i / WIDTH)]) / total
    }
    const inner = this.layer('forces.1', this.norm('forces.0', whole), WIDTH)
    gelu(inner)
    const forces = this.layer('forces.3', inner, WIDTH)
    const [cd, cl] = [0, 1].map((i) => forces[i] * parts['forces.spread'][i] + parts['forces.middle'][i])
    return { pressure, cd, cl }
  }
}

/**
 * Every triangle's corners, each with the direction its triangle faces and a weight for its area.
 *
 * On a flat side, many corners share a place and a direction. The network would give each the same
 * answer, so they are merged and their weights added, which is four times less work for the same result.
 */
export function cornerPoints({ vertices, triangles }: Mesh) {
  const found = new Map<string, number>()
  const values: number[] = []
  const weight: number[] = []
  const which = new Uint32Array(triangles.length)
  const normals = new Float32Array(triangles.length)
  let area = 0
  for (let t = 0; t < triangles.length; t += 3) {
    const [a, b, c] = [triangles[t] * 3, triangles[t + 1] * 3, triangles[t + 2] * 3]
    const u = [0, 1, 2].map((i) => vertices[b + i] - vertices[a + i])
    const v = [0, 1, 2].map((i) => vertices[c + i] - vertices[a + i])
    const cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    const size = Math.hypot(...cross)
    const facing = cross.map((value) => (size ? value / size : 0))
    normals.set(facing, t)
    area += size
    const direction = facing.map((value) => Math.round(value * 1e4) + 0).join()
    for (let corner = t; corner < t + 3; corner++) {
      const key = `${triangles[corner]} ${direction}`
      let place = found.get(key)
      if (place === undefined) {
        found.set(key, (place = weight.length))
        values.push(...vertices.slice(triangles[corner] * 3, triangles[corner] * 3 + 3), ...facing)
        weight.push(0)
      }
      weight[place] += size
      which[corner] = place
    }
  }
  const average = area / (triangles.length / 3)
  return {
    points: {
      values: new Float32Array(values),
      weight: Float32Array.from(weight, (size) => size / average),
      count: weight.length,
    },
    which, // the merged point each triangle corner became
    normals, // one direction per triangle
  }
}

const GENTLE = Math.cos((30 * Math.PI) / 180)

/** Smooth one value per triangle corner across gentle bends, but not across sharp edges. */
export function blendCorners(values: ArrayLike<number>, triangles: Uint32Array, normals: Float32Array) {
  const meeting = new Map<number, number[]>()
  triangles.forEach((vertex, corner) => {
    const corners = meeting.get(vertex)
    if (corners) corners.push(corner)
    else meeting.set(vertex, [corner])
  })
  const blended = new Float32Array(triangles.length)
  for (const corners of meeting.values()) {
    for (const here of corners) {
      const n = here - (here % 3)
      let sum = 0
      let count = 0
      for (const other of corners) {
        const m = other - (other % 3)
        const alike = normals[n] * normals[m] + normals[n + 1] * normals[m + 1] + normals[n + 2] * normals[m + 2]
        if (alike <= GENTLE) continue
        sum += values[other]
        count++
      }
      blended[here] = count ? sum / count : values[here]
    }
  }
  return blended
}

/** The pressure at every triangle corner of a car, and the network's own drag and lift. */
export function airOn(network: Network, mesh: Mesh) {
  const { points, which, normals } = cornerPoints(mesh)
  const { pressure, cd, cl } = network.run(points)
  const corners = Float32Array.from(which, (place) => pressure[place])
  return { pressure: blendCorners(corners, mesh.triangles, normals), cd, cl }
}
