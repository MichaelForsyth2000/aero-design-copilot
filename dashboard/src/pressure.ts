// Suction is blue, no push is light grey and the strongest push is orange
const SUCTION = [37, 125, 224]
const NEUTRAL = [236, 238, 240]
const PUSH = [244, 114, 48]

/** The colour of a pressure coefficient, as red, green and blue from 0 to 255. */
export function pressureColour(pressure: number): number[] {
  const end = pressure < 0 ? SUCTION : PUSH
  const strength = Math.min(Math.abs(pressure), 1)
  return NEUTRAL.map((from, c) => from + (end[c] - from) * strength)
}
