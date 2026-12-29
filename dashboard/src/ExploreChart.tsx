import { scaleLinear } from 'd3-scale'
import { useMemo, useState, type PointerEvent } from 'react'
import { SIZES } from './api'
import type { Car, Size } from './api'
import { nearest } from './nearest'
import { NAMES } from './Sliders'

type Measure = Size | 'slant_angle' | 'cl'
type Design = Omit<Car, 'run'>
type Props = { cars: Car[]; design?: Design; onPick: (car: Car) => void }

const AXES: Record<Measure, string> = {
  slant_angle: 'Rear slope angle (degrees)',
  cl: 'Lift coefficient',
  ...(Object.fromEntries(SIZES.map((size) => [size, `${NAMES[size]} (mm)`])) as Record<Size, string>),
}

const WIDTH = 440
const HEIGHT = 330
const EDGE = { left: 44, right: 10, top: 10, bottom: 42 }

export function ExploreChart({ cars, design, onPick }: Props) {
  const [across, setAcross] = useState<Measure>('slant_angle')
  const [hovered, setHovered] = useState(-1)

  const { x, y, spots } = useMemo(() => {
    const range = (measure: Measure | 'cd') => {
      const values = cars.map((car) => car[measure])
      return [Math.min(...values), Math.max(...values)]
    }
    const x = scaleLinear(range(across), [EDGE.left, WIDTH - EDGE.right]).nice(6)
    const y = scaleLinear(range('cd'), [HEIGHT - EDGE.bottom, EDGE.top]).nice(5)
    return { x, y, spots: cars.map((car) => ({ x: x(car[across]), y: y(car.cd) })) }
  }, [cars, across])

  const find = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    const scale = WIDTH / box.width
    const pointer = { x: (event.clientX - box.left) * scale, y: (event.clientY - box.top) * scale }
    return nearest(spots, pointer, 18)
  }

  const car = cars[hovered]
  const spot = spots[hovered]

  return (
    <section className="explore" aria-label="Explore">
      <h2>Explore</h2>
      <div className="controls">
        <label>
          Compare drag with
          <select value={across} onChange={(event) => setAcross(event.target.value as Measure)}>
            {Object.entries(AXES).map(([measure, name]) => (
              <option key={measure} value={measure}>{name}</option>
            ))}
          </select>
        </label>
        <label>
          Load car
          <select
            value=""
            onChange={(event) => onPick(cars.find((car) => car.run === Number(event.target.value))!)}
          >
            <option value="" disabled>Choose</option>
            {cars.map((car) => (
              <option key={car.run} value={car.run}>
                {car.run} (drag {car.cd.toFixed(3)})
              </option>
            ))}
          </select>
        </label>
      </div>
      <ul className="legend">
        <li className="simulated">Simulated cars</li>
        {design && <li className="design">This design</li>}
      </ul>
      <div className="plot">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          role="img"
          aria-label={`Drag against ${AXES[across].toLowerCase()} for ${cars.length} simulated cars`}
          style={{ cursor: car ? 'pointer' : 'default' }}
          onPointerMove={(event) => setHovered(find(event))}
          onPointerLeave={() => setHovered(-1)}
          onPointerDown={(event) => {
            const picked = cars[find(event)]
            if (picked) onPick(picked)
          }}
        >
          {y.ticks(5).map((tick) => (
            <g key={tick}>
              <line className="grid" x1={EDGE.left} x2={WIDTH - EDGE.right} y1={y(tick)} y2={y(tick)} />
              <text x={EDGE.left - 8} y={y(tick)} dy="0.35em" textAnchor="end">{tick.toFixed(1)}</text>
            </g>
          ))}
          {x.ticks(6).map((tick) => (
            <text key={tick} x={x(tick)} y={HEIGHT - EDGE.bottom + 18} textAnchor="middle">{tick}</text>
          ))}
          <text x={(EDGE.left + WIDTH - EDGE.right) / 2} y={HEIGHT - 5} textAnchor="middle">
            {AXES[across]}
          </text>
          <text transform={`translate(11 ${(HEIGHT - EDGE.bottom) / 2}) rotate(-90)`} textAnchor="middle">
            Drag coefficient
          </text>
          {spots.map((place, index) => (
            <circle key={cars[index].run} className="simulated" cx={place.x} cy={place.y} r={4} />
          ))}
          {spot && <circle className="simulated hovered" cx={spot.x} cy={spot.y} r={6} />}
          {design && (
            <circle className="design" cx={x(design[across])} cy={y(design.cd)} r={7} />
          )}
        </svg>
        {car && (
          <div
            className="tip"
            style={{
              left: `${(spot.x / WIDTH) * 100}%`,
              top: `${(spot.y / HEIGHT) * 100}%`,
              transform: `translate(${spot.x > WIDTH / 2 ? 'calc(-100% - 12px)' : '12px'}, -50%)`,
            }}
          >
            <strong>Car {car.run}</strong>
            <span>Drag {car.cd.toFixed(3)}</span>
            <span>Lift {car.cl.toFixed(3)}</span>
          </div>
        )}
      </div>
      <p>
        Select a dot to load that car. The simulations are{' '}
        <a href="https://huggingface.co/datasets/neashton/ahmedml">AhmedML</a> by Ashton et al.,{' '}
        <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.
      </p>
    </section>
  )
}
