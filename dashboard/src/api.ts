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

/** A question the copilot was asked in testing, and what it said. */
export type Recorded = { question: string; answer: string }

export type Start = {
  limits: Record<Size, { min: number; max: number; median: number }>
  range_check: Record<string, number> | null // share of unseen cars inside their drag range
  pressure_error: number | null
  airflow_grid: AirflowGrid
  airflow_cars?: number[] // only on the public page, which has the airflow of a few cars
  recorded?: Recorded[]
  cars: Car[]
}

export type Drawing = {
  vertices: number[]
  triangles: number[]
  pressure: number[] | null // one per triangle corner, once the 3D network is trained
}

export type Prediction = Drawing & {
  cd: number
  cl: number
  cd_range: [number, number]
  cl_range: [number, number]
  unusual: boolean
  slant_angle: number
  closest_car: number
}

/** The 3D network's guess for a file that is not like the simulated cars, and why it is not. */
export type Guess = Drawing & { cd: number; cl: number; reason: string }

export type Placing = { up: number; turns: number }
type Common = Placing & { shrunk: boolean; gap: number } // gap to the closest car body, in mm
export type Upload = Common & ({ sizes: Sizes; guess: null } | { sizes: null; guess: Guess })

export const help: string = 'Start the Python server, then reload this page.'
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

/** The lowest-drag shape found, with the predicted drag before and after. */
export type Improvement = { sizes: Sizes; before: number; after: number }

export async function getImprovement(sizes: Sizes, signal: AbortSignal): Promise<Improvement> {
  const reply = await ask('/api/improve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(sizes),
    signal,
  })
  return reply.json()
}

export type Step = {
  tool: 'predict_car' | 'find_lower_drag' | 'find_simulated_cars' | 'look_up_results' | 'show_car'
  worked: boolean
}

export type ChatReply = {
  chat: string // which conversation this belongs to
  text: string
  sizes: Sizes | null // the design the copilot wants to show
  unsupported: string[] // numbers in the text that no tool returned
  steps: Step[]
}

export async function sendMessage(text: string, sizes: Sizes, chat?: string): Promise<ChatReply> {
  const reply = await ask('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, sizes, chat }),
  })
  return reply.json()
}

export const saveLink = (sizes: Sizes, kind: 'stl' | 'step') =>
  `/api/save/car.${kind}?${new URLSearchParams(SIZES.map((size) => [size, String(sizes[size])]))}`

/** Leave out the placing to let the server work out which way round the shape goes. */
export async function sendFile(file: File, signal: AbortSignal, placing?: Placing): Promise<Upload> {
  const query = new URLSearchParams({ name: file.name })
  if (placing) {
    query.set('up', String(placing.up))
    query.set('turns', String(placing.turns))
  }
  return (await ask(`/api/upload?${query}`, { method: 'POST', body: file, signal })).json()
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
