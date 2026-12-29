// Read someone's own STL file, stand it like the simulated cars and see if it is one.
// The Python version is upload.py. Nothing leaves the visitor's computer.

import { SIZES, type Placing, type Sizes } from '../api'
import { airOn, blendCorners, cornerPoints, type Network } from './network'
import { makeRandom } from './random'
import { buildMesh, check, GROUND_GAP, type Mesh } from './shape'

const MOST_TRIANGLES = 200_000
const LONGEST_EDGE = 0.04 // metres; colours need corners in the middle of flat sides too
const CLOSE_ENOUGH = 5 // mm between the file and a car body the model knows
const MOST_POINTS = 10_000 // the most the network can do without a long wait
const NETWORK_POINTS = 4096 // spread over a shape that has more

type Point = [number, number, number]

// Which way of the file ends up pointing upwards: +z, -z, +y, -y, +x, -x
const UPS: ((p: Point) => Point)[] = [
  ([x, y, z]) => [x, y, z],
  ([x, y, z]) => [x, -y, -z],
  ([x, y, z]) => [x, -z, y],
  ([x, y, z]) => [x, z, -y],
  ([x, y, z]) => [-z, y, x],
  ([x, y, z]) => [z, y, -x],
]

function readBinary(data: DataView, count: number) {
  const corners = new Float64Array(count * 9)
  for (let t = 0; t < count; t++) {
    for (let i = 0; i < 9; i++) corners[t * 9 + i] = data.getFloat32(84 + t * 50 + 12 + i * 4, true)
  }
  return corners
}

/** Three corners for every triangle, from either kind of STL file. */
export function readStl(file: ArrayBuffer): Float64Array {
  const data = new DataView(file)
  const count = file.byteLength >= 84 ? data.getUint32(80, true) : 0
  let corners: Float64Array
  if (count && file.byteLength >= 84 + 50 * count) {
    if (count > MOST_TRIANGLES) {
      throw new Error(
        `it has ${count.toLocaleString('en-GB')} triangles and this page can take ` +
        `${MOST_TRIANGLES.toLocaleString('en-GB')}. Save a coarser copy and try that`,
      )
    }
    corners = readBinary(data, count)
  } else {
    const text = new TextDecoder().decode(file)
    if (!/^\s*solid/i.test(text)) throw new Error('it is not an STL file, or part of it is missing')
    corners = Float64Array.from(
      [...text.matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)].flatMap(([, x, y, z]) => [+x, +y, +z]),
    )
    if (corners.length > MOST_TRIANGLES * 9) throw new Error('it has too many triangles for this page')
  }
  const { low, high } = box(corners)
  const flat = low.some((value, axis) => !(high[axis] - value > 0) || !Number.isFinite(high[axis] - value))
  if (corners.length < 36 || corners.length % 9 || flat || corners.some(Number.isNaN)) {
    throw new Error('the file has no solid shape in it')
  }
  return corners
}

function box(points: ArrayLike<number>) {
  const low: Point = [Infinity, Infinity, Infinity]
  const high: Point = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < points.length; i++) {
    low[i % 3] = Math.min(low[i % 3], points[i])
    high[i % 3] = Math.max(high[i % 3], points[i])
  }
  return { low, high, size: high.map((value, axis) => value - low[axis]) as Point }
}

/** Work out the units, or shrink the shape to one metre. */
export function toMetres(points: Float64Array) {
  const longest = Math.max(...box(points).size)
  const unit = [1, 1000].find((unit) => longest / unit >= 0.5 && longest / unit <= 2)
  return { points: points.map((value) => value / (unit ?? longest)), shrunk: unit === undefined }
}

/** Turn the shape, then stand it where the simulated cars stood. */
export function place(points: Float64Array, { up, turns }: Placing) {
  const turned = new Float64Array(points.length)
  for (let i = 0; i < points.length; i += 3) {
    let [x, y, z] = UPS[up]([points[i], points[i + 1], points[i + 2]])
    for (let turn = 0; turn < turns; turn++) [x, y] = [-y, x]
    turned.set([x, y, z], i)
  }
  const { low, high } = box(turned)
  const shift = [high[0], (low[1] + high[1]) / 2, low[2] - GROUND_GAP]
  return turned.map((value, i) => value - shift[i % 3])
}

/** How far each point is from the car's exact surface, in mm. */
export function distanceToSurface([length, height, width, diameter, slantLength, slantHeight]: number[], points: Float64Array) {
  const radius = diameter / 2
  const slantSize = Math.hypot(slantLength, slantHeight)
  const away = new Float64Array(points.length / 3)
  for (let i = 0; i < away.length; i++) {
    const x = points[3 * i] * 1000 + length
    const up = (points[3 * i + 2] - GROUND_GAP) * 1000
    /** Distance to a side that curves in at the nose. */
    const rounded = (across: number, half: number) => {
      const ahead = radius - x
      const over = across - (half - radius)
      return ahead > 0 && over > 0 ? Math.hypot(ahead, over) - radius : Math.max(across - half, -x)
    }
    const slope = ((x - (length - slantLength)) * slantHeight + (up - height) * slantLength) / slantSize
    away[i] = Math.abs(Math.max(
      rounded(Math.abs(points[3 * i + 1]) * 1000, width / 2),
      rounded(Math.abs(up - height / 2), height / 2), x - length, slope,
    ))
  }
  return away
}

/**
 * The six sizes that fit these surface points best, and how far off they are in mm.
 *
 * Length, width and height can be measured. The other three are found by least squares: work out
 * how each one changes the gaps, step towards smaller gaps, and take shorter steps if that fails.
 */
export function matchBody(points: Float64Array): { sizes: number[]; gap: number } {
  const [length, width, height] = box(points).size.map((value) => value * 1000)
  const smallest = Math.min(length, width, height)
  const low = [1, 1, 1]
  const high = [0.9 * smallest, 0.5 * length, 0.95 * height]
  const gaps = (rest: number[]) => distanceToSurface([length, height, width, ...rest], points)
  const total = (values: Float64Array) => values.reduce((sum, value) => sum + value * value, 0)

  let rest = [0.6 * smallest, 0.16 * length, 0.4 * height]
  let now = gaps(rest)
  let caution = 0.01
  for (let round = 0; round < 60; round++) {
    const slopes = rest.map((value, i) => {
      const step = value + 0.01 > high[i] ? -0.01 : 0.01
      const moved = gaps(rest.map((other, j) => (j === i ? value + step : other)))
      return moved.map((gap, p) => (gap - now[p]) / step)
    })
    const square = slopes.map((a) => slopes.map((b) => a.reduce((sum, value, p) => sum + value * b[p], 0)))
    const pull = slopes.map((a) => -a.reduce((sum, value, p) => sum + value * now[p], 0))
    let better = false
    while (!better && caution < 1e8) {
      const step = solve3(square.map((row, i) => row.map((value, j) => (i === j ? value * (1 + caution) + 1e-9 : value))), pull)
      const next = rest.map((value, i) => Math.min(Math.max(value + step[i], low[i]), high[i]))
      const then = gaps(next)
      if (total(then) < total(now)) {
        better = total(now) - total(then) > 1e-8 * total(now)
        rest = next
        now = then
        caution /= 10
        if (!better) return finish()
      } else caution *= 10
    }
    if (!better) break
  }
  return finish()

  function finish() {
    const sorted = now.slice().sort()
    return { sizes: [length, height, width, ...rest], gap: sorted[Math.round(0.99 * (sorted.length - 1))] }
  }
}

/** Solve three equations with three unknowns (Cramer's rule). */
function solve3(m: number[][], right: number[]) {
  const det = (a: number[][]) =>
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
    a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
    a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
  const whole = det(m)
  return [0, 1, 2].map((c) =>
    whole ? det(m.map((row, r) => row.map((value, i) => (i === c ? right[r] : value)))) / whole : 0,
  )
}

/** Points spread evenly over the surface, and the direction each one faces. */
export function sample(corners: Float64Array, count: number) {
  const random = makeRandom(0)
  const triangles = corners.length / 9
  const running = new Float64Array(triangles)
  const facing = new Float64Array(triangles * 3)
  let area = 0
  for (let t = 0; t < triangles; t++) {
    const c = corners.subarray(t * 9, t * 9 + 9)
    const u = [c[3] - c[0], c[4] - c[1], c[5] - c[2]]
    const v = [c[6] - c[0], c[7] - c[1], c[8] - c[2]]
    const cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    const size = Math.hypot(...cross)
    if (size) facing.set(cross.map((value) => value / size), t * 3)
    running[t] = area += size / 2
  }
  const points = new Float64Array(count * 3)
  const directions = new Float64Array(count * 3)
  for (let i = 0; i < count; i++) {
    // Find the triangle this share of the area falls in
    const wanted = ((i + random()) / count) * area
    let first = 0
    let last = triangles - 1
    while (first < last) {
      const half = (first + last) >> 1
      if (running[half] < wanted) first = half + 1
      else last = half
    }
    let [u, v] = [random(), random()]
    if (u + v > 1) [u, v] = [1 - u, 1 - v]
    for (let axis = 0; axis < 3; axis++) {
      const a = corners[first * 9 + axis]
      points[i * 3 + axis] =
        a + u * (corners[first * 9 + 3 + axis] - a) + v * (corners[first * 9 + 6 + axis] - a)
      directions[i * 3 + axis] = facing[first * 3 + axis]
    }
  }
  return { points, directions, area }
}

/** Add the points that stick out furthest, because they set the length, width and height. */
function withExtremes(points: Float64Array, corners: Float64Array) {
  const { low, high } = box(corners)
  const extra: number[] = []
  for (let axis = 0; axis < 3; axis++) {
    for (const end of [low, high]) {
      const i = corners.findIndex((value, i) => i % 3 === axis && value === end[axis]) - axis
      extra.push(corners[i], corners[i + 1], corners[i + 2])
    }
  }
  return new Float64Array([...points, ...extra])
}

/** Try all 24 ways to place the shape and keep the one most like a simulated car. */
export function bestWayRound(corners: Float64Array): Placing {
  const points = withExtremes(sample(corners, 400).points, corners)
  const longest = Math.max(...box(points).size)
  const ways = UPS.flatMap((_, up) =>
    [0, 1, 2, 3].map((turns) => {
      const placed = place(points, { up, turns })
      // If nothing fits, a shape most likely points along its longest side
      const sideways = Number(box(placed).size[0] < 0.999 * longest)
      return { up, turns, sideways, gap: Math.round(matchBody(placed).gap * 10) / 10 }
    }),
  )
  const fits = ways.filter((way) => way.gap < CLOSE_ENOUGH)
  const [{ up, turns }] = (fits.length ? fits : ways).sort((a, b) => a.sideways - b.sideways || a.gap - b.gap)
  return { up, turns }
}

/** Join the loose triangles at their corners, and split long edges. */
function toMesh(corners: Float64Array): Mesh {
  const vertices: number[] = []
  const found = new Map<string, number>()
  const add = (x: number, y: number, z: number) => {
    const key = `${Math.round(x * 1e6)} ${Math.round(y * 1e6)} ${Math.round(z * 1e6)}`
    let index = found.get(key)
    if (index === undefined) {
      found.set(key, (index = vertices.length / 3))
      vertices.push(x, y, z)
    }
    return index
  }
  const waiting: number[] = []
  for (let i = 0; i < corners.length; i += 3) waiting.push(add(corners[i], corners[i + 1], corners[i + 2]))
  const triangles: number[] = []
  const long = (a: number, b: number) =>
    Math.hypot(...[0, 1, 2].map((axis) => vertices[a * 3 + axis] - vertices[b * 3 + axis]))
  while (waiting.length) {
    const [c, b, a] = [waiting.pop()!, waiting.pop()!, waiting.pop()!]
    if (a === b || b === c || c === a) continue
    const [from, to, tip, length] = ([[a, b, c], [b, c, a], [c, a, b]] as const)
      .map(([from, to, tip]) => [from, to, tip, long(from, to)] as const)
      .reduce((most, edge) => (edge[3] > most[3] ? edge : most))
    if (length <= LONGEST_EDGE || triangles.length > MOST_TRIANGLES * 3) {
      triangles.push(a, b, c)
      continue
    }
    const half = add(
      (vertices[from * 3] + vertices[to * 3]) / 2,
      (vertices[from * 3 + 1] + vertices[to * 3 + 1]) / 2,
      (vertices[from * 3 + 2] + vertices[to * 3 + 2]) / 2,
    )
    waiting.push(from, half, tip, half, to, tip)
  }
  return { vertices: new Float64Array(vertices), triangles: new Uint32Array(triangles) }
}

/** Swap two corners of every triangle if the shape is inside out. */
function faceOutwards(corners: Float64Array) {
  let volume = 0
  for (let i = 0; i < corners.length; i += 9) {
    const [ax, ay, az, bx, by, bz, cx, cy, cz] = corners.subarray(i, i + 9)
    volume += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
  }
  if (volume >= 0) return corners
  return corners.map((_, i) => corners[i % 9 < 3 ? i : i % 9 < 6 ? i + 3 : i - 3])
}

/** What the 3D network expects around any shape, from points spread evenly over it. */
function guessAir(network: Network, corners: Float64Array) {
  const mesh = toMesh(corners)
  const drawing = { vertices: Array.from(mesh.vertices), triangles: Array.from(mesh.triangles) }
  const { pressure, cd, cl } =
    cornerPoints(mesh).points.count <= MOST_POINTS ? airOn(network, mesh) : airOnMany(network, mesh, corners)
  return { cd, cl, ...drawing, pressure: Array.from(pressure) }
}

/** For very detailed shapes: ask about fewer points, then colour each corner from the ones around it. */
function airOnMany(network: Network, { vertices, triangles }: Mesh, corners: Float64Array) {
  const { points, directions } = sample(corners, NETWORK_POINTS)
  const values = new Float32Array(NETWORK_POINTS * 6)
  for (let i = 0; i < NETWORK_POINTS; i++) {
    values.set(points.subarray(i * 3, i * 3 + 3), i * 6)
    values.set(directions.subarray(i * 3, i * 3 + 3), i * 6 + 3)
  }
  const air = network.run({ values, weight: new Float32Array(NETWORK_POINTS).fill(1), count: NETWORK_POINTS })

  // Use the closest points on the same side of the shape
  const CELL = 0.05
  const cells = new Map<string, number[]>()
  const cellOf = (value: number) => Math.floor(value / CELL)
  for (let i = 0; i < NETWORK_POINTS; i++) {
    const key = [0, 1, 2].map((axis) => cellOf(points[i * 3 + axis])).join()
    cells.set(key, [...(cells.get(key) ?? []), i])
  }
  const normals = new Float32Array(triangles.length)
  const pressure = new Float32Array(triangles.length)
  for (let t = 0; t < triangles.length; t += 3) {
    const at = (corner: number, axis: number) => vertices[triangles[t + corner] * 3 + axis]
    const u = [0, 1, 2].map((axis) => at(1, axis) - at(0, axis))
    const v = [0, 1, 2].map((axis) => at(2, axis) - at(0, axis))
    const cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    const size = Math.hypot(...cross) || 1
    normals.set(cross.map((value) => value / size), t)
    for (let corner = 0; corner < 3; corner++) {
      const [x, y, z] = [at(corner, 0), at(corner, 1), at(corner, 2)]
      let sum = 0
      let share = 0
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
        for (const i of cells.get(`${cellOf(x) + dx},${cellOf(y) + dy},${cellOf(z) + dz}`) ?? []) {
          const alike =
            directions[i * 3] * normals[t] + directions[i * 3 + 1] * normals[t + 1] +
            directions[i * 3 + 2] * normals[t + 2]
          if (alike < 0.7) continue
          const squared = (points[i * 3] - x) ** 2 + (points[i * 3 + 1] - y) ** 2 + (points[i * 3 + 2] - z) ** 2
          const near = 1 / (squared + 2e-4) ** 2
          sum += near * air.pressure[i]
          share += near
        }
      }
      pressure[t + corner] = share ? sum / share : 0
    }
  }
  return { cd: air.cd, cl: air.cl, pressure: blendCorners(pressure, triangles, normals) }
}

const looseCorners = ({ vertices, triangles }: Mesh) => {
  const corners = new Float64Array(triangles.length * 3)
  triangles.forEach((vertex, i) => corners.set(vertices.subarray(vertex * 3, vertex * 3 + 3), i * 3))
  return corners
}

export function openStl(file: ArrayBuffer, network: Network, insideLimits: (sizes: Sizes) => boolean, placing?: Placing) {
  const { points: metres, shrunk } = toMetres(readStl(file))
  const loose = faceOutwards(metres)
  const way = placing ?? bestWayRound(loose)
  const corners = place(loose, way)
  const { points, area } = sample(corners, 4000)
  const { sizes: found, gap } = matchBody(withExtremes(points, corners))
  const sizes = Object.fromEntries(SIZES.map((size, i) => [size, found[i]])) as Sizes
  let matches = false
  if (gap < CLOSE_ENOUGH) {
    try {
      check(sizes)
      // A shape with a side missing can lie on the body everywhere, but its area gives it away
      matches = Math.abs(area / sample(looseCorners(buildMesh(sizes)), 1).area - 1) < 0.05
    } catch {
      // Not a shape the sliders can make
    }
  }
  const reply = { ...way, shrunk, gap }
  if (matches && insideLimits(sizes)) return { ...reply, sizes, guess: null }
  // No range here: nothing like this was in the simulations, so there is nothing to test it on
  const reason = matches
    ? 'it is the right kind of shape, but its sizes are outside the simulated cars'
    : gap < CLOSE_ENOUGH
      ? 'part of its surface is missing or there is extra surface inside'
      : `parts of it are ${gap.toFixed(0)} mm away from the closest car body that was simulated`
  return { ...reply, sizes: null, guess: { ...guessAir(network, corners), reason } }
}
