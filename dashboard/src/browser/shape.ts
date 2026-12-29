// The car's 3D shape. The same sums as src/aero_copilot/shape.py, so the two always draw the same car

import { SIZES, type Sizes } from '../api'

export const GROUND_GAP = 0.05
const NOSE_STEPS = 16
const BODY_STEPS = 24
const SIDE_STEPS = 12

export type Mesh = { vertices: Float64Array; triangles: Uint32Array }

/** Stop with the reason if these sizes (mm) cannot make a car. */
export function check(sizes: Sizes) {
  if (Math.min(...SIZES.map((size) => sizes[size])) <= 0) throw new Error('every size must be above zero')
  if (sizes.nose_diameter >= Math.min(sizes.height, sizes.width)) {
    throw new Error('the nose is too round for this height and width')
  }
  if (sizes.slant_height >= sizes.height) throw new Error('the rear slope drops lower than the floor')
  if (sizes.slant_length + sizes.nose_diameter / 2 >= sizes.length) {
    throw new Error('the rear slope runs into the nose')
  }
}

export const slantAngle = (sizes: Sizes) =>
  (Math.atan2(sizes.slant_height, sizes.slant_length) * 180) / Math.PI

/** Space inside the car in litres. */
export function volume(sizes: Sizes) {
  const [length, height, width, diameter, slantLength, slantHeight] = SIZES.map((size) => sizes[size] / 100)
  const radius = diameter / 2
  const nose =
    2 * (height + width) * radius ** 2 * (1 - Math.PI / 4) - 4 * radius ** 3 * (5 / 3 - Math.PI / 2)
  return length * height * width - nose - ((slantLength * slantHeight) / 2) * width
}

const between = (from: number, to: number, steps: number) =>
  Array.from({ length: steps }, (_, i) => from + ((to - from) * i) / (steps - 1))

/** Rectangular slices from nose to tail, joined together and closed at both ends. In metres. */
export function buildMesh(sizes: Sizes): Mesh {
  const [length, height, width, diameter, slantLength, slantHeight] = SIZES.map((size) => sizes[size] / 1000)
  const radius = diameter / 2
  const slantStart = length - slantLength
  const slices = [
    ...between(0, Math.PI / 2, NOSE_STEPS).map((angle) => radius * (1 - Math.cos(angle))),
    ...between(radius, slantStart, BODY_STEPS).slice(1),
    ...between(slantStart, length, BODY_STEPS / 2).slice(1),
  ]

  // Once around a slice: along the floor, up, back along the roof, down
  const around = 4 * SIDE_STEPS
  const edge = Array.from({ length: around }, (_, i) => {
    const t = (i % SIDE_STEPS) / SIDE_STEPS
    const [across, up] = [[t, 0], [1, t], [1 - t, 1], [0, 1 - t]][Math.floor(i / SIDE_STEPS)]
    return [across * 2 - 1, up]
  })
  const vertices: number[] = []
  for (const x of slices) {
    const inset = radius - Math.sqrt(radius ** 2 - Math.max(radius - x, 0) ** 2)
    const half = width / 2 - inset
    const high = height - inset - (Math.max(x - slantStart, 0) * slantHeight) / slantLength
    for (const [across, up] of edge) {
      vertices.push(x - length, half * across, GROUND_GAP + inset + (high - inset) * up)
    }
  }

  const triangles: number[] = []
  const after = (i: number) => (i + 1) % around
  for (let slice = 0; slice < slices.length - 1; slice++) {
    const here = slice * around
    for (let i = 0; i < around; i++) {
      triangles.push(here + i, here + after(i), here + around + i)
    }
    for (let i = 0; i < around; i++) {
      triangles.push(here + after(i), here + around + after(i), here + around + i)
    }
  }
  for (const [start, nose] of [[0, true], [(slices.length - 1) * around, false]] as const) {
    const middle = [0, 0, 0]
    for (let i = 0; i < around; i++) {
      for (let axis = 0; axis < 3; axis++) middle[axis] += vertices[(start + i) * 3 + axis] / around
    }
    const centre = vertices.length / 3
    vertices.push(...middle)
    for (let i = 0; i < around; i++) {
      if (nose) triangles.push(centre, start + after(i), start + i)
      else triangles.push(centre, start + i, start + after(i))
    }
  }
  return { vertices: new Float64Array(vertices), triangles: new Uint32Array(triangles) }
}
