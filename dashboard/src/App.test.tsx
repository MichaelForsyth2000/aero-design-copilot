import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { buildStreaks, follow, type Airflow } from './airflow'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { SIZES, type Sizes, type Start } from './api'
import { App } from './App'
import type { Backend } from './backend'
import { nearest } from './nearest'
import { pressureColour } from './pressure'

const sizes = Object.fromEntries(SIZES.map((size) => [size, 200])) as Sizes
const start = {
  limits: Object.fromEntries(SIZES.map((size) => [size, { min: 100, max: 300, median: 200 }])),
  range_check: { 'Random cars': 0.94, 'Highest-drag cars': 0.43 },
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
  if (path === '/api/improve') {
    const start = JSON.parse(String(options?.body)) as Sizes
    if (start.length > 290) return Response.json({ detail: 'something broke' }, { status: 500 })
    return Response.json({ sizes: { ...start, width: 150 }, before: 0.2, after: 0.15 })
  }
  if (path === '/api/chat') {
    const { text, sizes, chat } = JSON.parse(String(options?.body))
    if (text === 'break') return Response.json({ detail: 'no sign-in was found' }, { status: 502 })
    const wide = text === 'make it wider'
    return Response.json({
      chat: chat ?? 'first',
      text: chat ? `Still in the ${chat} chat.` : 'The drag is 0.280.',
      sizes: wide ? { ...sizes, width: 280 } : null,
      unsupported: text === 'guess' ? ['0.280'] : [],
      steps: [{ tool: 'predict_car', worked: true }],
    })
  }
  if (path.startsWith('/api/upload')) {
    const query = new URL(path, 'http://test').searchParams
    if (query.get('name') === 'notes.stl') {
      return Response.json({ detail: 'the file has no solid shape in it' }, { status: 422 })
    }
    const common = { up: Number(query.get('up')), turns: Number(query.get('turns')), shrunk: false, gap: 0.3 }
    if (query.get('name') === 'car.stl') {
      return Response.json({ ...common, sizes: { ...sizes, width: 270 }, guess: null })
    }
    const reason = 'parts of it are 85 mm away from the closest car body that was simulated'
    const guess = { cd: 0.383, cl: 0, reason, vertices: [], triangles: [], pressure: [] }
    return Response.json({ ...common, sizes: null, guess })
  }
  const asked = JSON.parse(String(options?.body)) as Sizes
  if (asked.slant_height > 280) {
    return Response.json({ detail: 'the rear slope drops lower than the floor' }, { status: 422 })
  }
  return Response.json({
    cd: asked.width / 1000, cl: 0, cd_range: [asked.width / 1000 - 0.03, asked.width / 1000 + 0.03],
    cl_range: [-0.1, 0.1], unusual: asked.length > 280, slant_angle: 30, closest_car: 7, vertices: [], triangles: [],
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

const choose = (name: string) =>
  fireEvent.change(screen.getByLabelText('STL or STEP file'), {
    target: { files: [new File(['solid'], name)] },
  })

test('drag comes with a range and how often the ranges were right', async () => {
  open()
  await screen.findByText('0.170 to 0.230')
  screen.getByText(/94% of random cars but only 43% of the highest-drag ones/)
})

test('a shape unlike the simulated cars gets a warning', async () => {
  open()
  await screen.findByText('0.200')
  expect(screen.queryByText(/trust the prediction less/)).toBeNull()
  fireEvent.change(screen.getByLabelText(/^Length/), { target: { value: '290' } })
  await screen.findByText(/trust the prediction less/)
})

test('a file that matches a known car body sets the sliders', async () => {
  open()
  await screen.findByText('0.200')
  choose('car.stl')
  await screen.findByText('0.270')
  screen.getByText(/matches a car body the model knows, to within 0.3 mm/)
})

test('any other file gets a rough guess with a warning until a slider moves', async () => {
  open()
  await screen.findByText('0.200')
  choose('ball.step')
  await screen.findByText(/parts of it are 85 mm away/)
  screen.getByText('0.38')
  expect(screen.queryByText(/0.170 to 0.230/)).toBeNull()
  fireEvent.click(screen.getByText('Turn'))
  await vi.waitFor(() => expect(server.mock.lastCall?.[0]).toContain('turns=1'))
  fireEvent.change(screen.getByLabelText(/^Width/), { target: { value: '260' } })
  await screen.findByText('0.260')
  expect(screen.queryByText(/85 mm/)).toBeNull()
})

test('a file that cannot be read says why', async () => {
  open()
  await screen.findByText('0.200')
  choose('notes.stl')
  expect((await screen.findByRole('alert')).textContent).toContain('no solid shape')
})

test('the search moves the sliders and says what it saved', async () => {
  open()
  await screen.findByText('0.200')
  fireEvent.click(screen.getByText('Find lower drag'))
  await screen.findByText(/from 0.200 to 0.150 \(25% less\)/)
  await screen.findByText('0.150')
  expect(screen.getByText('STEP').getAttribute('href')).toContain('width=150')
  fireEvent.change(screen.getByLabelText(/^Width/), { target: { value: '260' } })
  expect(screen.queryByText(/25% less/)).toBeNull()
})

test('a search that fails says so', async () => {
  open()
  await screen.findByText('0.200')
  fireEvent.change(screen.getByLabelText(/^Length/), { target: { value: '295' } })
  fireEvent.click(screen.getByText('Find lower drag'))
  expect((await screen.findByRole('alert')).textContent).toContain('something broke')
  screen.getByText('Find lower drag')
})

const askCopilot = async (text: string) => {
  fireEvent.change(await screen.findByLabelText('Ask the copilot'), { target: { value: text } })
  fireEvent.click(screen.getByText('Send'))
}

test('the copilot answers and puts its design on the sliders', async () => {
  open()
  await askCopilot('make it wider')
  await screen.findByText('The drag is 0.280.')
  screen.getByText('Copilot predicted a design')
  await waitFor(() =>
    expect(screen.getByLabelText<HTMLInputElement>(/^Width/).value).toBe('280'),
  )
  await askCopilot('and now?')
  await screen.findByText('Still in the first chat.')
})

test('a slider moved while the copilot works stays where it was put', async () => {
  open()
  await askCopilot('make it wider')
  fireEvent.change(screen.getByLabelText(/^Width/), { target: { value: '150' } })
  const show = await screen.findByText('Show this design')
  expect(screen.getByLabelText<HTMLInputElement>(/^Width/).value).toBe('150')
  fireEvent.click(show)
  expect(screen.getByLabelText<HTMLInputElement>(/^Width/).value).toBe('280')
})

test('numbers that no tool returned are pointed out', async () => {
  open()
  await askCopilot('guess')
  await screen.findByText(/^Do not rely on 0.280/)
})

test('a failed message can be sent again', async () => {
  open()
  await askCopilot('break')
  expect((await screen.findByRole('alert')).textContent).toContain('no sign-in was found')
  expect(screen.getByLabelText<HTMLInputElement>('Ask the copilot').value).toBe('break')
})

test('the public page works without a server or a copilot', async () => {
  let paint = (_: number[]) => {}
  const saveStl = vi.fn()
  const drawn: (number[] | null | undefined)[] = []
  const offline: Backend = {
    help: '',
    getStart: async () => ({
      ...start, airflow_cars: [8], recorded: [{ question: 'Is it fast?', answer: 'I cannot say.' }],
    }) as unknown as Start,
    getPrediction: async (sizes) => {
      if (sizes.slant_height > 280) throw new Error('the rear slope drops lower than the floor')
      return {
        cd: sizes.width / 1000, cl: 0, cd_range: [0, 1], cl_range: [0, 1], unusual: false,
        slant_angle: 30, closest_car: 7, vertices: [], triangles: [], pressure: null,
      }
    },
    getPressure: () => new Promise((done) => { paint = done }),
    getImprovement: async (sizes) => ({ sizes, before: 0.2, after: 0.2 }),
    sendFile: async () => { throw new Error('this page can only read STL files') },
    getAirflow: async (run, grid) => ({ run, grid, velocity: new Float32Array(12) }),
    saveStl,
  }
  render(<App backend={offline} view={({ prediction }) => (drawn.push(prediction.pressure), null)} />)
  // The drag does not wait for the colours
  await screen.findByText('0.200')
  screen.getByText('Working out the pressure on this shape.')
  paint([0.5])
  await screen.findByText(/typically off by 12%/)
  expect(drawn.at(-1)).toEqual([0.5])
  // Only cars whose airflow was saved are offered
  screen.getByText('Show airflow of car 8')
  fireEvent.click(screen.getByText('Is it fast?'))
  screen.getByText('I cannot say.')
  expect(screen.queryByLabelText('Ask the copilot')).toBeNull()
  fireEvent.click(screen.getByText('Save this shape as STL'))
  expect(saveStl).toHaveBeenCalledOnce()
  choose('car.step')
  expect((await screen.findByRole('alert')).textContent).toContain('can only read STL')
})
