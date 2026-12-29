import type * as browser from './browser/backend'
import type * as server from './api'

/**
 * Where the answers come from. On your own machine that is the Python server (api.ts). The public
 * page has no server, so the same questions are answered in the browser (browser/backend.ts).
 */
export type Backend = Pick<
  typeof server, 'getStart' | 'getPrediction' | 'getImprovement' | 'sendFile' | 'getAirflow' | 'help'
> &
  Partial<Pick<typeof browser, 'getPressure' | 'saveStl'>>
