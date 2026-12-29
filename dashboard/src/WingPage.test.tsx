import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { toStl } from './stl'
import { WingPage, wingStl } from './WingPage'
import type { WingViewProps } from './WingView'
import { bestSoFar, heightAt, outline, pressureAlong, type FinishedWing, type Step } from './wings'

// Three slices of a tiny wing: back edge, underside, front edge, top, back edge
const shape = (lift: number) => ({
  x: [0, 1, 2].map(() => [1000, 500, 0, 500, 1000]),
  z: [0, 1, 2].map(() => [0, -50, 0, 50 + lift, 0]),
})
const design = {
  twist_inner: 0, twist_outer: 0, twist_tip: -3, camber: 0.02, rear_camber: 0, rear_thickness: 0,
}
const finished = (name: string, drag: number, suction: number): FinishedWing => ({
  ...shape(0), name, how: 'somehow', design, drag: { '176k points': drag },
  pressure: [0, 1, 2].map(() => [0.2, 0.1, 1, suction, 0.2]),
})
const step = (drag: number | null, allowed = true): Step => ({ ...shape(10), drag, allowed, design })
const wings = {
  half_span: 17, speed: 0.78, y: [0, 9000, 17000],
  wings: {
    plain: finished('Plain wing', 160, -1.2), ai: finished('AI search', 80, -0.8),
    adjoint: finished('Adjoint method', 78, -0.7),
  },
  searches: {
    ai: { chosen_from: 1, steps: [step(120), step(70, false), step(90), step(null)] },
    adjoint: { chosen_from: 1, steps: [step(100), step(79)] },
  },
}

const view = ({ shown }: WingViewProps) => <p>{shown.pressure ? 'coloured' : 'grey'}</p>
beforeEach(() => vi.stubGlobal('fetch', async () => Response.json(wings)))
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

test('the table compares the plain wing with the chosen one', async () => {
  render(<WingPage view={view} />)
  await screen.findByText('50%')
  fireEvent.click(screen.getByRole('radio', { name: /^Adjoint/ }))
  await screen.findByText('51%')
  screen.getByText('Adjoint method: drag of each wing it simulated')
})

test('a wing from the search shows its own drag, and no pressures', async () => {
  render(<WingPage view={view} />)
  const slider = await screen.findByLabelText('Wing number')
  screen.getByText('coloured')
  fireEvent.change(slider, { target: { value: '0' } })
  screen.getByText('grey')
  screen.getByText('120.0 counts of drag on the coarse mesh')
  fireEvent.change(slider, { target: { value: '3' } })
  screen.getByText('Its simulation never settled')
  fireEvent.click(screen.getByRole('radio', { name: /^Plain/ }))
  screen.getByText('coloured')
})

test('the replay runs through every wing and ends on the finished one', async () => {
  render(<WingPage view={view} />)
  const play = await screen.findByRole('button', { name: 'Play' })
  vi.useFakeTimers()
  fireEvent.click(play)
  act(() => void vi.advanceTimersByTime(1))
  screen.getByText('Wing 1 of 4')
  act(() => void vi.advanceTimersByTime(750))
  screen.getByText('Wing 2 of 4')
  for (let i = 0; i < 3; i++) act(() => void vi.advanceTimersByTime(750))
  screen.getByText('coloured')
  screen.getByRole('button', { name: 'Play' })
})

test('missing wings are explained', async () => {
  vi.stubGlobal('fetch', async () => new Response('', { status: 404 }))
  render(<WingPage view={view} />)
  expect((await screen.findByRole('alert')).textContent).toContain('export_wings.py')
})

test('only wings that were allowed to win count as the best so far', () => {
  expect(bestSoFar(wings.searches.ai.steps)).toEqual([120, 120, 90, 90])
})

test('a slice separates the top from the underside', () => {
  const { top, under } = pressureAlong(wings.wings.plain, 1)
  expect(top).toEqual([[0, 1], [0.5, -1.2], [1, 0.2]])
  expect(under).toEqual([[0, 1], [0.5, 0.1], [1, 0.2]])
  expect(heightAt(top, 0.25)).toBeCloseTo(-0.1)
  expect(outline(wings.searches.ai.steps[0], wings.wings.plain, 0)[3]).toEqual([0.5, 0.06])
})

test('an STL file holds every real triangle, facing outwards', async () => {
  // A pyramid with corners at 0 and 1, and a fifth triangle that is only a line
  const corners = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]
  const file = toStl(corners, [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3, 0, 1, 1], 1000)
  const data = new DataView(await file.arrayBuffer())
  expect(data.getUint32(80, true)).toBe(4)
  expect(data.byteLength).toBe(84 + 4 * 50)
  expect(data.getFloat32(84 + 8, true)).toBe(-1) // the bottom faces down
  expect(data.getFloat32(84 + 12 + 16, true)).toBe(1000) // in mm
})

test('a saved wing is closed and faces outwards', async () => {
  const data = new DataView(await wingStl(wings.wings.plain, wings.y).arrayBuffer())
  let volume = 0
  for (let t = 0; t < data.getUint32(80, true); t++) {
    const [a, b, c] = [0, 1, 2].map((corner) =>
      [0, 1, 2].map((axis) => data.getFloat32(84 + 50 * t + 12 + 12 * corner + 4 * axis, true)))
    // Its ends are open here, but they stand upright and so add nothing along x
    const area = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
    volume += (area * (a[0] + b[0] + c[0])) / 6
  }
  // Two triangles of 500 by 100 mm back to back, 34 m long
  expect(volume / 1e9).toBeCloseTo(0.05 * 34, 3)
})
