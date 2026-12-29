import { scaleLinear } from 'd3-scale'
import { useState } from 'react'
import { heightAt, outline, pressureAlong, type FinishedWing, type Grid, type Point } from './wings'

const WIDTH = 440
const EDGE = { left: 44, right: 10 }
const PLOT = { top: 10, bottom: 210 }
const SECTION = { middle: 292, height: 340 }

const x = scaleLinear([0, 1], [EDGE.left, WIDTH - EDGE.right])
const y = scaleLinear([-1.5, 1.3], [PLOT.top, PLOT.bottom]) // suction upwards, as engineers draw it
const chord = x(1) - x(0)

const path = (points: Point[]) =>
  points.map(([a, b], i) => `${i ? 'L' : 'M'}${a.toFixed(1)} ${b.toFixed(1)}`).join('')
const curve = (line: Point[]) => path(line.map(([a, b]) => [x(a), y(b)]))

type Props = {
  plain: FinishedWing
  /** The wing on the screen, or nothing if that is the plain one. */
  other?: { name: string; grid: Grid; finished?: FinishedWing }
  row: number
}

/** The pressure and the shape at one distance from the root, for the plain wing and another. */
export function SliceChart({ plain, other, row }: Props) {
  const [place, setPlace] = useState<number>()
  const lines = [
    { style: 'plain', name: plain.name, ...pressureAlong(plain, row) },
    ...(other?.finished
      ? [{ style: 'other', name: other.name, ...pressureAlong(other.finished, row) }]
      : []),
  ]
  const shapes = [
    { style: 'plain', points: outline(plain, plain, row) },
    ...(other ? [{ style: 'other', points: outline(other.grid, plain, row) }] : []),
  ]
  return (
    <>
      <ul className="legend lines">
        <li className="plain">{plain.name}</li>
        {other && <li className="other">{other.name}</li>}
      </ul>
      <div className="plot">
        <svg
          viewBox={`0 0 ${WIDTH} ${SECTION.height}`}
          role="img"
          aria-label="Pressure and shape of this slice of the wing"
          onPointerMove={(event) => {
            const box = event.currentTarget.getBoundingClientRect()
            const across = x.invert(((event.clientX - box.left) * WIDTH) / box.width)
            setPlace(across >= 0 && across <= 1 ? across : undefined)
          }}
          onPointerLeave={() => setPlace(undefined)}
        >
          {[-1, 0, 1].map((tick) => (
            <g key={tick}>
              <line className="grid" x1={EDGE.left} x2={WIDTH - EDGE.right} y1={y(tick)} y2={y(tick)} />
              <text x={EDGE.left - 8} y={y(tick)} dy="0.35em" textAnchor="end">
                {String(tick).replace('-', '\u2212')}
              </text>
            </g>
          ))}
          <text transform={`translate(11 ${(PLOT.top + PLOT.bottom) / 2}) rotate(-90)`} textAnchor="middle">
            Pressure, suction up
          </text>
          {lines.map(({ style, top, under }) => (
            <g key={style} className={`curve ${style}`}>
              <path d={curve(top)} />
              <path className="under" d={curve(under)} />
            </g>
          ))}
          {place !== undefined && (
            <line className="cross" x1={x(place)} x2={x(place)} y1={PLOT.top} y2={PLOT.bottom} />
          )}
          {/* True proportions: up and along use the same scale */}
          {shapes.map(({ style, points }) => (
            <path
              key={style}
              className={`section ${style}`}
              d={path(points.map(([a, b]) => [x(a), SECTION.middle - b * chord]))}
            />
          ))}
          <text x={EDGE.left} y={PLOT.bottom + 20}>Front edge</text>
          <text x={WIDTH - EDGE.right} y={PLOT.bottom + 20} textAnchor="end">Back edge</text>
        </svg>
        {place !== undefined && lines.length > 0 && (
          <div
            className="tip"
            style={{
              left: `${(x(place) / WIDTH) * 100}%`,
              top: 0,
              transform: `translateX(${place > 0.5 ? 'calc(-100% - 12px)' : '12px'})`,
            }}
          >
            {lines.map(({ style, name, top, under }) => (
              <span key={style}>
                {name}: top {heightAt(top, place).toFixed(2)}, underside {heightAt(under, place).toFixed(2)}
              </span>
            ))}
          </div>
        )}
      </div>
    </>
  )
}
