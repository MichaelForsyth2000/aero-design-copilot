import type { ReactNode } from 'react'
import { SIZES } from './api'
import type { Size, Sizes, Start } from './api'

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
  children: ReactNode
}

export function Sliders({ limits, sizes, slantAngle, onChange, onReset, children }: Props) {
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
      <button type="button" onClick={onReset}>Reset shape</button>
      {children}
    </section>
  )
}
