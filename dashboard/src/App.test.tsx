import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { buildStreaks, follow, type Airflow } from './airflow'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { SIZES, type Sizes } from './api'
import { App } from './App'
import { nearest } from './nearest'
import { pressureColour } from './pressure'

const sizes = Object.fromEntries(SIZES.map((size) => [size, 200])) as Sizes
const start = {
  limits: Object.fromEntries(SIZES.map((size) => [size, { min: 100, max: 300, median: 200 }])),
  typical_error: { cd: 0.01, cl: 0.034 },
  pressure_error: 0.12,
  airflow_grid: { left: -1, right: 1, columns: 3, bottom: 0, top: 1, rows: 2 },
  cars: [
    { run: 7, ...sizes, slant_angle: 20, cd: 0.25, cl: -0.1 },
    { run: 8, ...sizes, width: 290, slant_angle: 40, cd: 0.41, cl: 0.2 },
  ],
}

// A pretend server: drag is the width in metres, and very steep slopes are refused
const server = vi.fn(async (path: string, options?: RequestInit) => {
  if (path === '/api/cars') return Response.json(start)
  if (path === '/api/airflow/7') return new Response(new Float32Array(12))
  if (path === '/api/airflow/8') {
    return Response.json({ detail: 'its slice could not be downloaded' }, { status: 502 })
  }
  const asked = JSON.parse(String(options?.body)) as Sizes
  if (asked.slant_height > 280) {
    return Response.json({ detail: 'the rear slope drops lower than the floor' }, { status: 422 })
  }
  return Response.json({
    cd: asked.width / 1000, cl: 0, slant_angle: 30, closest_car: 7, vertices: [], triangles: [],
    pressure: [0.5],
  })
})

beforeEach(() => vi.stubGlobal('fetch', server))
afterEach(cleanup)

const open = () => render(<App view={() => null} />)

test('moving a slider updates the predicted drag', async () => {
  open()
  await screen.findByText('0.200')
  fireEvent.change(screen.getByLabelText(/^Width/), { target: { value: '260' } })
  await screen.findByText('0.260')
})

test('loading a simulated car moves the sliders', async () => {
  open()
  await screen.findByText('0.200')
  fireEvent.change(screen.getByLabelText(/^Load car/), { target: { value: '8' } })
  await screen.findByText('0.290')
  expect(screen.getByLabelText<HTMLInputElement>(/^Width/).value).toBe('290')
})

test('an impossible shape explains the problem and keeps the last result', async () => {
  open()
  await screen.findByText('0.200')
  fireEvent.change(screen.getByLabelText(/^Rear slope drop/), { target: { value: '290' } })
  expect((await screen.findByRole('alert')).textContent).toContain('drops lower than the floor')
  screen.getByText('0.200')
})

test('airflow shows for a simulated car and goes away when a slider moves', async () => {
  open()
  fireEvent.click(await screen.findByText('Show airflow of car 7'))
  await screen.findByText(/^Average airflow through the middle of car 7/)
  fireEvent.change(screen.getByLabelText(/^Width/), { target: { value: '260' } })
  expect(screen.queryByText(/^Average airflow/)).toBeNull()
})

test('airflow that cannot be downloaded says so', async () => {
  open()
  fireEvent.click(await screen.findByText('Show airflow of car 7'))
  await screen.findByText(/^Average airflow/)
  fireEvent.change(screen.getByLabelText(/^Load car/), { target: { value: '8' } })
  expect((await screen.findByRole('alert')).textContent).toContain('car 8 is not available')
})

test('smoke follows the wind and stops at the edge', () => {
  const velocity = new Float32Array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
  const air: Airflow = { run: 1, velocity, grid: start.airflow_grid }
  const path = follow(air, -0.5, 0.5)
  expect(path[10][0]).toBeCloseTo(0)
  expect(path[10][1]).toBeCloseTo(0.5)
  expect(path[path.length - 1][0]).toBeLessThan(1)
  const streaks = buildStreaks(air, 5)
  expect(streaks.position.length).toBe(streaks.age.length * 3)
})

test('the pressure key says how accurate it is and makes way for the airflow', async () => {
  open()
  await screen.findByText(/typically off by 12%/)
  fireEvent.click(screen.getByText('Show airflow of car 7'))
  await screen.findByText(/^Average airflow/)
  expect(screen.queryByText(/typically off by 12%/)).toBeNull()
})

test('suction is blue, push is orange, and both stop at full strength', () => {
  expect(pressureColour(-1)).toEqual([37, 125, 224])
  expect(pressureColour(-3)).toEqual(pressureColour(-1))
  expect(pressureColour(1)).toEqual([244, 114, 48])
})

test('the pointer finds the closest dot, but only within reach', () => {
  const spots = [{ x: 0, y: 0 }, { x: 10, y: 0 }]
  expect(nearest(spots, { x: 8, y: 0 }, 5)).toBe(1)
  expect(nearest(spots, { x: 50, y: 0 }, 5)).toBe(-1)
})
