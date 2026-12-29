import { scaleLinear, scaleLog } from 'd3-scale'
import { useEffect, useRef, useState } from 'react'
import { nearest } from './nearest'
import { bestSoFar, type Step } from './wings'

const HEIGHT = 132
const EDGE = { left: 46, right: 14, top: 12, bottom: 24 }
const TICKS = [80, 100, 130, 160, 200]
const PACE = 750 // milliseconds for each wing

/** The width of an element, kept up to date. */
function useWidth(fallback: number) {
  const box = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(fallback)
  useEffect(() => {
    if (!box.current || typeof ResizeObserver === 'undefined') return
    const watcher = new ResizeObserver(([entry]) => setWidth(Math.max(entry.contentRect.width, 240)))
    watcher.observe(box.current)
    return () => watcher.disconnect()
  }, [])
  return [box, width] as const
}

type Props = {
  title: string
  steps: Step[]
  chosenFrom: number // the first wings were chosen before the search began
  step?: number // which wing is on the screen, if it is one of these
  onStep: (step: number | undefined) => void
}

/** Every wing a search simulated, in order. Press Play to watch the wing change shape. */
export function SearchReplay({ title, steps, chosenFrom, step, onStep }: Props) {
  const [box, width] = useWidth(690)
  const [playing, setPlaying] = useState(false)
  const [hovered, setHovered] = useState(-1)

  useEffect(() => {
    if (!playing) return
    const timer = setTimeout(() => {
      const next = step === undefined ? 0 : step + 1
      if (next < steps.length) onStep(next)
      else {
        setPlaying(false)
        onStep(undefined) // finish on the winning wing, with its pressures
      }
    }, step === undefined ? 0 : PACE)
    return () => clearTimeout(timer)
  }, [playing, step, steps, onStep])

  const drags = steps.flatMap(({ drag }) => (drag === null ? [] : [drag]))
  const x = scaleLinear([1, steps.length], [EDGE.left, width - EDGE.right])
  // Equal steps up mean equal percentages, so small gains near the end can still be seen
  const y = scaleLog([0.93 * Math.min(...drags), 1.05 * Math.max(...drags)], [HEIGHT - EDGE.bottom, EDGE.top])
  const ticks = TICKS.filter((tick) => tick > y.domain()[0] && tick < y.domain()[1])
  const spots = steps.map(({ drag }, i) => ({ x: x(i + 1), y: drag === null ? -99 : y(drag) }))
  const best = bestSoFar(steps)
  const line = best
    .map((drag, i) => (drag === undefined ? '' : `${best[i - 1] === undefined ? 'M' : 'H'}${x(i + 1)}${best[i - 1] === undefined ? ` ${y(drag)}` : `V${y(drag)}`}`))
    .join('')
  const pick = (index: number) => {
    setPlaying(false)
    onStep(index)
  }
  const tip = steps[hovered]
  return (
    <section className="replay" aria-label="How it was found">
      <div className="replay-head">
        <button type="button" onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</button>
        <h2>{title}</h2>
        <ul className="legend">
          {chosenFrom > 1 && <li className="spread">Spread out in advance</li>}
          <li className="simulated">Chosen by the search</li>
          {steps.some(({ allowed }) => !allowed) && <li className="barred">Bends the root too much</li>}
        </ul>
      </div>
      <div className="plot" ref={box}>
        <svg
          viewBox={`0 0 ${width} ${HEIGHT}`}
          role="img"
          aria-label={`Drag of the ${steps.length} wings it simulated, in order`}
          style={{ cursor: tip ? 'pointer' : 'default' }}
          onPointerMove={(event) => {
            const edge = event.currentTarget.getBoundingClientRect()
            setHovered(nearest(spots, { x: event.clientX - edge.left, y: event.clientY - edge.top }, 18))
          }}
          onPointerLeave={() => setHovered(-1)}
          onClick={() => hovered >= 0 && pick(hovered)}
        >
          {ticks.map((tick) => (
            <g key={tick}>
              <line className="grid" x1={EDGE.left} x2={width - EDGE.right} y1={y(tick)} y2={y(tick)} />
              <text x={EDGE.left - 12} y={y(tick)} dy="0.35em" textAnchor="end">{tick}</text>
            </g>
          ))}
          <path className="best" d={line} />
          {steps.map(({ drag, allowed }, i) =>
            drag === null ? null : (
              <circle
                key={i}
                className={[
                  i < chosenFrom ? 'spread' : 'simulated',
                  allowed ? '' : 'barred',
                  i === step ? 'design' : '',
                  i === hovered ? 'hovered' : '',
                ].join(' ')}
                cx={spots[i].x}
                cy={spots[i].y}
                r={i === step ? 7 : 4.5}
              />
            ),
          )}
        </svg>
        {tip && (
          <div
            className="tip"
            style={{
              left: spots[hovered].x,
              top: spots[hovered].y,
              transform: `translate(${spots[hovered].x > width / 2 ? 'calc(-100% - 12px)' : '12px'}, -50%)`,
            }}
          >
            <strong>Wing {hovered + 1}</strong>
            <span>{tip.drag?.toFixed(1)} counts</span>
            {!tip.allowed && <span>Bends the root more than the plain wing</span>}
          </div>
        )}
        <input
          type="range"
          aria-label="Wing number"
          aria-valuetext={step === undefined ? 'The finished wing' : `Wing ${step + 1} of ${steps.length}`}
          min={0}
          max={steps.length - 1}
          value={step ?? steps.length - 1}
          style={{ '--filled': `${((step ?? steps.length - 1) / Math.max(steps.length - 1, 1)) * 100}%` } as React.CSSProperties}
          onChange={(event) => pick(event.target.valueAsNumber)}
        />
      </div>
    </section>
  )
}
