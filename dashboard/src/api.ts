// Everything the page asks the Python server for

import type { Airflow } from './airflow'

export const SIZES = [
  'length', 'height', 'width', 'nose_diameter', 'slant_length', 'slant_height',
] as const

export type Size = (typeof SIZES)[number]
export type Sizes = Record<Size, number>
export type Car = Sizes & { run: number; slant_angle: number; cd: number; cl: number }

export type AirflowGrid = {
  left: number
  right: number
  columns: number
  bottom: number
  top: number
  rows: number
}

export type Start = {
  limits: Record<Size, { min: number; max: number; median: number }>
  typical_error: { cd: number; cl: number } | null
  pressure_error: number | null
  airflow_grid: AirflowGrid
  cars: Car[]
}

export type Prediction = {
  cd: number
  cl: number
  slant_angle: number
  closest_car: number
  vertices: number[]
  triangles: number[]
  pressure: number[] | null // one per triangle corner, once the 3D network is trained
}

const SILENT = 'the prediction server is not answering'

async function ask(path: string, options?: RequestInit): Promise<Response> {
  const reply = await fetch(path, options).catch(() => {
    throw new Error(SILENT)
  })
  if (reply.ok) return reply
  const problem = await reply.json().catch(() => null)
  throw new Error(typeof problem?.detail === 'string' ? problem.detail : SILENT)
}

export const getStart = async (): Promise<Start> => (await ask('/api/cars')).json()

export async function getPrediction(sizes: Sizes, signal: AbortSignal): Promise<Prediction> {
  const reply = await ask('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(sizes),
    signal,
  })
  return reply.json()
}

export async function getAirflow(
  run: number, grid: AirflowGrid, signal: AbortSignal,
): Promise<Airflow> {
  const reply = await ask(`/api/airflow/${run}`, { signal })
  return { run, grid, velocity: new Float32Array(await reply.arrayBuffer()) }
}

export function pickSizes(car: Sizes): Sizes {
  return Object.fromEntries(SIZES.map((size) => [size, car[size]])) as Sizes
}
