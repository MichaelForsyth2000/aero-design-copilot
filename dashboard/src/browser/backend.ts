// Stands in for the Python server on the public page, with the same functions as api.ts

import type { Airflow } from '../airflow'
import type { AirflowGrid, Improvement, Placing, Prediction, Size, Sizes, Start, Upload } from '../api'
import { download, toStl } from '../stl'
import { CarModel, type CarFile } from './carModel'
import { buildMesh } from './shape'
import type { Job } from './worker'

const at = (name: string) => new URL(`model/${name}`, document.baseURI).href

async function fetchFile(name: string) {
  const reply = await fetch(at(name)).catch(() => null)
  if (!reply?.ok) throw new Error('part of the page could not be downloaded')
  return reply
}

export const help: string = 'Check your connection, then reload this page.'

let file: CarFile
let model: CarModel

/** One background worker. A job that is replaced before it starts is never run. */
class Helper {
  private worker?: Worker
  private running?: { id: number; done: (answer: unknown) => void; fail: (error: Error) => void }
  private waiting: { job: Job; signal: AbortSignal; done: (answer: unknown) => void; fail: (error: Error) => void }[] = []
  private count = 0

  private open() {
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
    worker.postMessage({ setup: { car: file, weights: at('network.bin') } })
    worker.addEventListener('message', ({ data }) => {
      const job = this.running
      this.running = undefined
      if (data.problem) job?.fail(new Error(data.problem))
      else job?.done(data.answer)
      this.next()
    })
    worker.addEventListener('error', () => {
      // Start again with a new worker next time
      worker.terminate()
      this.worker = undefined
      this.running?.fail(new Error('the calculation stopped early'))
      this.running = undefined
      this.next()
    })
    return worker
  }

  ask<Answer>(job: Job, signal: AbortSignal) {
    return new Promise<Answer>((done, fail) => {
      this.waiting.push({ job, signal, done: done as (answer: unknown) => void, fail })
      this.next()
    })
  }

  private next() {
    if (this.running) return
    this.waiting = this.waiting.filter(({ signal }) => !signal.aborted)
    const first = this.waiting.shift()
    if (!first) return
    this.worker ??= this.open()
    this.running = { id: ++this.count, done: first.done, fail: first.fail }
    this.worker.postMessage({ id: this.count, job: first.job })
  }
}
const colours = new Helper()
const searches = new Helper() // a separate one, so a long search does not hold up the colours

export async function getStart(): Promise<Start> {
  file = await (await fetchFile('car.json')).json()
  model = new CarModel(file)
  const { exact_limits, range_check, pressure_error, airflow, recorded } = file
  return {
    range_check, pressure_error, recorded,
    limits: Object.fromEntries(
      // Whole numbers for the sliders' ends, but the exact middle car, as the recorded answers used it
      Object.entries(file.limits).map(([size, ends]) => [size, { ...ends, median: exact_limits[size as Size].median }]),
    ) as Start['limits'],
    airflow_grid: airflow.grid, airflow_cars: airflow.cars, cars: model.cars,
  }
}

/** Drag and lift take a few thousandths of a second. The pressure is worked out afterwards. */
export async function getPrediction(sizes: Sizes): Promise<Prediction> {
  const { vertices, triangles } = buildMesh(sizes)
  return {
    ...model.predict(sizes),
    vertices: Array.from(vertices), triangles: Array.from(triangles), pressure: null,
  }
}

export const getPressure = (sizes: Sizes, signal: AbortSignal) =>
  colours.ask<number[]>({ kind: 'pressure', sizes }, signal)

export const getImprovement = (sizes: Sizes, signal: AbortSignal) =>
  searches.ask<Improvement>({ kind: 'improve', sizes }, signal)

export async function sendFile(file: File, signal: AbortSignal, placing?: Placing): Promise<Upload> {
  if (!/\.stl$/i.test(file.name)) throw new Error('this page can only read STL files')
  return colours.ask({ kind: 'open', file: await file.arrayBuffer(), placing }, signal)
}

export async function getAirflow(run: number, grid: AirflowGrid, signal: AbortSignal): Promise<Airflow> {
  const bytes = new Int8Array(await (await fetchFile(`air_${run}.bin`)).arrayBuffer())
  signal.throwIfAborted()
  const inside = -128 // the car itself, where there is no air
  return {
    run, grid,
    velocity: Float32Array.from(bytes, (value) => (value === inside ? NaN : value / file.airflow.steps)),
  }
}

export function saveStl(sizes: Sizes) {
  const { vertices, triangles } = buildMesh(sizes)
  download(toStl(vertices, triangles, 1000), 'car.stl')
}
