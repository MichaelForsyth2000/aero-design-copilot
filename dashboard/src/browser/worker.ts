// The slow jobs, away from the page so the sliders never freeze

import type { Placing, Sizes } from '../api'
import { CarModel, type CarFile } from './carModel'
import { airOn, Network } from './network'
import { buildMesh, check } from './shape'
import { openStl } from './upload'

export type Job =
  | { kind: 'pressure' | 'improve'; sizes: Sizes }
  | { kind: 'open'; file: ArrayBuffer; placing?: Placing }
export type Setup = { car: CarFile; weights: string } // where to download the network from

let model: CarModel
let network: Promise<Network>

async function work(job: Job) {
  if (job.kind !== 'open') check(job.sizes)
  if (job.kind === 'improve') return model.improve(job.sizes)
  const ready = await network
  if (job.kind === 'open') {
    return openStl(job.file, ready, (sizes) => model.insideLimits(sizes), job.placing)
  }
  return Array.from(airOn(ready, buildMesh(job.sizes)).pressure)
}

async function loadNetwork({ car, weights }: Setup) {
  const reply = await fetch(weights).catch(() => null)
  if (!reply?.ok) throw new Error('the 3D network could not be downloaded')
  return new Network(await reply.arrayBuffer(), car.network)
}

addEventListener('message', async ({ data }: MessageEvent<{ setup: Setup } | { id: number; job: Job }>) => {
  if ('setup' in data) {
    model = new CarModel(data.setup.car)
    network = loadNetwork(data.setup)
    network.catch(() => {}) // reported when a job needs it
    return
  }
  const { id, job } = data
  try {
    postMessage({ id, answer: await work(job) })
  } catch (error) {
    postMessage({ id, problem: error instanceof Error ? error.message : String(error) })
  }
})
