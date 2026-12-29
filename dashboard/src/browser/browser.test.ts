// The public page has its own copy of the model, so these check it against Python's answers

import { readFileSync } from 'node:fs'
import { expect, test } from 'vitest'
import { SIZES, type Sizes } from '../api'
import { toStl } from '../stl'
import { CarModel, type CarFile } from './carModel'
import { airOn, cornerPoints, Network } from './network'
import python from './python-answers.json'
import { buildMesh, volume, type Mesh } from './shape'
import { openStl, readStl } from './upload'

const file: CarFile = JSON.parse(readFileSync('public/model/car.json', 'utf8'))
const model = new CarModel(file)
const weights = readFileSync('public/model/network.bin')
const network = new Network(new Uint8Array(weights).buffer, file.network)
const middle = Object.fromEntries(SIZES.map((size) => [size, file.exact_limits[size].median])) as Sizes
const inside = (sizes: Sizes) => model.insideLimits(sizes)

test('drag, lift, their ranges and the warnings are the same as in Python', () => {
  for (const { sizes, ...expected } of python.designs) {
    const found = model.predict(sizes)
    expect(found.cd).toBeCloseTo(expected.cd, 9)
    expect(found.cl).toBeCloseTo(expected.cl, 9)
    ;[0, 1].forEach((end) => {
      expect(found.cd_range[end]).toBeCloseTo(expected.cd_range[end], 9)
      expect(found.cl_range[end]).toBeCloseTo(expected.cl_range[end], 9)
    })
    expect([found.unusual, found.closest_car]).toEqual([expected.unusual, expected.closest_car])
  }
  expect(python.designs.some((design) => design.unusual)).toBe(true)
})

test('the 3D shape is the same as in Python', () => {
  const { vertices, triangles } = buildMesh(middle)
  expect([vertices.length / 3, triangles.length / 3]).toEqual([python.mesh.corners, python.mesh.triangles])
  python.mesh.some_vertices.flat().forEach((value, i) =>
    expect(vertices[Math.floor(i / 3) * 97 * 3 + (i % 3)]).toBeCloseTo(value, 9),
  )
  python.mesh.some_triangles.flat().forEach((value, i) =>
    expect(triangles[Math.floor(i / 3) * 97 * 3 + (i % 3)]).toBe(value),
  )
})

test('the 3D network gives the same pressure as in Python, with a quarter of the points', () => {
  const mesh = buildMesh(middle)
  expect(cornerPoints(mesh).points.count).toBeLessThan(mesh.triangles.length / 4)
  const air = airOn(network, mesh)
  expect(air.cd).toBeCloseTo(python.network.cd, 5)
  expect(air.cl).toBeCloseTo(python.network.cl, 5)
  python.network.pressure.forEach((value, i) => expect(air.pressure[i * 50]).toBeCloseTo(value, 4))
}, 30_000)

test('the search finds as low a drag as Python does, with as much space inside', () => {
  const { sizes, before, after } = model.improve(middle)
  expect(after).toBeLessThan(before)
  expect(Math.abs(after - python.improved.cd)).toBeLessThan(0.002)
  expect(volume(sizes)).toBeGreaterThan(0.999 * volume(middle))
}, 30_000)

const CAR: Sizes = {
  length: 1000, height: 280, width: 400, nose_diameter: 200, slant_length: 160, slant_height: 120,
}
const save = ({ vertices, triangles }: Mesh, scale = 1) => toStl(vertices, triangles, scale).arrayBuffer()

test('a car is recognised whichever way round and in whichever units it was drawn', async () => {
  const { vertices, triangles } = buildMesh(CAR)
  const turned = vertices.slice()
  // Standing on its tail, facing away and inside out
  for (let i = 0; i < turned.length; i += 3) turned.set([vertices[i + 1], vertices[i + 2], vertices[i]], i)
  const backwards = triangles.map((_, i) => triangles[i - (i % 3) + (2 - (i % 3))])
  for (const drawn of [await save({ vertices, triangles }), await save({ vertices: turned, triangles: backwards }, 1000)]) {
    const { sizes, gap, shrunk } = openStl(drawn, network, inside)
    expect(gap).toBeLessThan(0.5)
    expect(shrunk).toBe(false)
    SIZES.forEach((size) => expect(Math.abs(sizes![size] - CAR[size])).toBeLessThan(2))
  }
}, 30_000)

test('a shape that is not a car gets a rough guess and says why', async () => {
  const corners = [[0, 0, 0], [300, 0, 0], [0, 300, 0], [0, 0, 300]].flat()
  const pyramid = await toStl(corners, [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]).arrayBuffer()
  const { sizes, guess, shrunk } = openStl(pyramid, network, inside)
  expect(sizes).toBeNull()
  expect(shrunk).toBe(true)
  expect(guess!.reason).toMatch(/^parts of it are \d+ mm away/)
  expect(guess!.pressure!.length).toBe(guess!.triangles.length)
  expect(guess!.pressure!.every(Number.isFinite)).toBe(true)
}, 30_000)

test('a very detailed file gives nearly the same guess as a simple one', async () => {
  // Split every triangle in four, twice. Taller than any simulated car, so it needs a guess
  const { vertices, triangles } = buildMesh(CAR)
  const simple = openStl(await save({ vertices: vertices.map((v, i) => v * (i % 3 === 2 ? 1.6 : 1)), triangles }), network, inside)
  let list = Array.from(triangles, (corner) => Array.from(vertices.slice(corner * 3, corner * 3 + 3)))
  for (let round = 0; round < 2; round++) {
    list = Array.from({ length: list.length / 3 }, (_, t) => {
      const [a, b, c] = list.slice(t * 3, t * 3 + 3)
      const half = (p: number[], q: number[]) => p.map((value, axis) => (value + q[axis]) / 2)
      const [ab, bc, ca] = [half(a, b), half(b, c), half(c, a)]
      return [a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]
    }).flat()
  }
  const many = { vertices: Float64Array.from(list.flatMap(([x, y, z]) => [x, y, z * 1.6])), triangles: Uint32Array.from(list, (_, i) => i) }
  const detailed = openStl(await save(many), network, inside)
  expect(Math.abs(detailed.guess!.cd - simple.guess!.cd)).toBeLessThan(0.02)
  expect(detailed.guess!.pressure!.length).toBe(detailed.guess!.triangles.length)
}, 60_000)

test('awkward files are refused with a reason', async () => {
  const text = (content: string) => new TextEncoder().encode(content).buffer as ArrayBuffer
  const whole = await save(buildMesh(CAR))
  expect(() => readStl(new ArrayBuffer(0))).toThrow('not an STL file')
  expect(() => readStl(text('Shopping: eggs, milk'))).toThrow('not an STL file')
  expect(() => readStl(whole.slice(0, whole.byteLength / 2))).toThrow('part of it is missing')
  expect(() => readStl(text('solid empty\nendsolid empty'))).toThrow('no solid shape')
  const flat = await toStl([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], [0, 1, 2, 0, 2, 3, 0, 1, 3, 1, 2, 3]).arrayBuffer()
  expect(() => readStl(flat)).toThrow('no solid shape')
  const huge = new ArrayBuffer(84 + 50 * 200_001)
  new DataView(huge).setUint32(80, 200_001, true)
  expect(() => readStl(huge)).toThrow('200,001 triangles')
})

test('a text STL file with small and negative numbers is read', () => {
  const facet = (corners: string[]) =>
    `facet normal 0 0 1\nouter loop\n${corners.map((c) => `vertex ${c}`).join('\n')}\nendloop\nendfacet`
  const [a, b, c, d] = ['0 0 0', '1.5e+02 0 0', '0 -1.5E2 0', '0 0 1e-3']
  const file = `solid café\n${[[a, c, b], [a, b, d], [a, d, c], [b, c, d]].map(facet).join('\n')}\nendsolid`
  const corners = readStl(new TextEncoder().encode(file).buffer as ArrayBuffer)
  expect(corners.length).toBe(36)
  expect(corners[4]).toBe(-150)
})
