import type { ReactNode } from 'react'
import { SIZES } from './api'
import type { Improvement, Size, Sizes, Start } from './api'

export const NAMES: Record<Size, string> = {
  length: 'Length',
  height: 'Height',
  width: 'Width',
  nose_diameter: 'Nose roundness',
  slant_length: 'Rear slope length',
  slant_height: 'Rear slope drop',
}

type Props = {
  limits: Start['limits']
  sizes: Sizes
  slantAngle?: number
  onChange: (size: Size, value: number) => void
  onReset: () => void
  onImprove: () => void
  improving: boolean
  improvement?: Improvement
  problem?: string
  children: ReactNode
}

/** What the search found, in one or two sentences. */
function outcome({ before, after }: Improvement) {
  if (before - after < 0.001) return 'No lower-drag shape found with this much space inside.'
  const saved = ((1 - after / before) * 100).toFixed(0)
  return (
    `Predicted drag fell from ${before.toFixed(3)} to ${after.toFixed(3)} (${saved}% less), ` +
    'with at least as much space inside. No simulation has checked this shape yet.'
  )
}

export function Sliders({
  limits, sizes, slantAngle, onChange, onReset, onImprove, improving, improvement, problem, children,
}: Props) {
  return (
    <section className="sliders" aria-label="Shape">
      <h2>Shape</h2>
      {SIZES.map((size) => {
        const { min, max } = limits[size]
        const filled = ((sizes[size] - min) / (max - min)) * 100
        return (
          <label key={size}>
            <span>{NAMES[size]}</span>
            <span className="value">{Math.round(sizes[size])} mm</span>
            <input
              type="range"
              min={min}
              max={max}
              value={sizes[size]}
              style={{ '--filled': `${filled}%` } as React.CSSProperties}
              onChange={(event) => onChange(size, event.target.valueAsNumber)}
            />
          </label>
        )
      })}
      <p className="angle">
        <span>Rear slope angle</span>
        <span>{slantAngle === undefined ? '' : `${slantAngle.toFixed(1)}°`}</span>
      </p>
      <div className="actions">
        <button type="button" className="main" disabled={improving} onClick={onImprove}>
          {improving ? 'Searching' : 'Find lower drag'}
        </button>
        <button type="button" onClick={onReset}>Reset</button>
      </div>
      <p className="outcome" aria-live="polite">{improvement && outcome(improvement)}</p>
      {problem && <p role="alert">The search did not work: {problem}.</p>}
      {children}
    </section>
  )
}
