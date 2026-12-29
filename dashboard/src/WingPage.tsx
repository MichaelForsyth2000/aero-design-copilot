import { useCallback, useEffect, useMemo, useState, type ComponentType } from 'react'
import { SearchReplay } from './SearchReplay'
import { SliceChart } from './SliceChart'
import { download, toStl } from './stl'
import { CHANGES, getWings, type Design, type Grid, type SearchKey, type WingKey, type Wings } from './wings'
import { gridTriangles, type ShownWing, type WingViewProps } from './WingView'

const KEYS: WingKey[] = ['plain', 'ai', 'adjoint']
const MAIN = '176k points' // the simulation the pressures come from
const CHECKS: Record<string, string> = {
  '75k points': 'Coarse mesh',
  '176k points': 'Fine mesh',
  '176k points, Roe': 'Other method',
}

const degrees = (value: number) => `${value.toFixed(1).replace('-', '\u2212')}°`
const percent = (value: number) => `${(100 * value).toFixed(1)}%`
const CHANGE: Record<keyof Design, { name: string; show: (value: number) => string }> = {
  twist_inner: { name: 'Twist, a third of the way out', show: degrees },
  twist_outer: { name: 'Twist, two thirds out', show: degrees },
  twist_tip: { name: 'Twist at the tip', show: degrees },
  camber: { name: 'Curve of the section', show: percent },
  rear_camber: { name: 'Extra curve at the back', show: percent },
  rear_thickness: { name: 'Thickness moved back', show: (value) => value.toFixed(2) },
}

/** The whole wing as an STL file in mm, tip to tip. */
export function wingStl(grid: Grid, y: number[]) {
  const columns = grid.x[0].length
  const rows = [...y.keys()]
  const points = [...rows.slice(1).reverse().map((row) => [row, -1]), ...rows.map((row) => [row, 1])]
    .flatMap(([row, side]) => grid.x[row].flatMap((x, i) => [x, side * y[row], grid.z[row][i]]))
  return toStl(points, gridTriangles(2 * y.length - 1, columns))
}

type Props = { view: ComponentType<WingViewProps> }

export function WingPage({ view: View }: Props) {
  const [data, setData] = useState<Wings>()
  const [problem, setProblem] = useState<string>()
  const [chosen, setChosen] = useState<WingKey>('ai')
  const [search, setSearch] = useState<SearchKey>('ai')
  const [step, setStep] = useState<number>()
  const [picked, setPicked] = useState<number>()

  useEffect(() => {
    const request = new AbortController()
    getWings(request.signal)
      .then(setData)
      .catch((error) => {
        if (!request.signal.aborted) setProblem(error instanceof Error ? error.message : String(error))
      })
    return () => request.abort()
  }, [])

  const wing = data?.wings[chosen]
  const steps = data?.searches[search].steps
  const shown = useMemo<ShownWing | undefined>(() => {
    if (step !== undefined && steps) return { grid: steps[step] }
    return wing && { grid: wing, pressure: wing.pressure }
  }, [wing, steps, step])

  const show = useCallback(
    (next: number | undefined) => {
      setChosen(search)
      setStep(next)
    },
    [search],
  )

  if (!data || !wing || !steps || !shown) {
    return (
      <main className="waiting">
        {problem ? <p role="alert">Could not load the wings: {problem}.</p> : <p>Loading the wings</p>}
      </main>
    )
  }

  const { plain } = data.wings
  const trial = step === undefined ? undefined : steps[step]
  const name = trial ? `Wing ${step! + 1}` : wing.name
  const design = trial?.design ?? wing.design
  const other =
    trial || chosen !== 'plain' ? { name, grid: shown.grid, finished: trial ? undefined : wing } : undefined
  const slice = picked ?? Math.floor(0.4 * data.y.length)
  const place = data.y[slice] / data.y[data.y.length - 1]
  // Past this the tip is rounded off, so a slice says little
  const last = data.y.findLastIndex((y) => y <= 0.95 * data.y[data.y.length - 1])

  return (
    <div className="app">
      <section className="sliders" aria-label="Wing">
        <h2>Wing</h2>
        <fieldset className="choices">
          <legend className="hidden">Which wing to show</legend>
          {KEYS.map((key) => (
            <label key={key}>
              <input
                type="radio"
                name="wing"
                checked={chosen === key && !trial}
                onChange={() => {
                  setChosen(key)
                  setStep(undefined)
                  if (key !== 'plain') setSearch(key)
                }}
              />
              <span>{data.wings[key].name}</span>
              <span className="value">{data.wings[key].drag[MAIN].toFixed(1)}</span>
              <small>{data.wings[key].how}</small>
            </label>
          ))}
        </fieldset>
        <p className="units">Drag in counts of 0.0001, without friction. Every wing makes the same lift.</p>
        <h2>Shape of this wing</h2>
        <dl className="shape">
          {CHANGES.map((change) => (
            <div key={change}>
              <dt>{CHANGE[change].name}</dt>
              <dd>{CHANGE[change].show(design[change])}</dd>
            </div>
          ))}
        </dl>
        <button
          type="button"
          onClick={() => download(wingStl(shown.grid, data.y), `${name.toLowerCase().replaceAll(' ', '_')}.stl`)}
        >
          Save this wing as STL
        </button>
      </section>
      <div className="centre">
        <section className="view" aria-label="3D view">
          <View shown={shown} y={data.y} slice={slice} />
          <div className="air caption">
            {trial ? (
              <p>
                <strong>Wing {step! + 1} of {steps.length}</strong>{' '}
                {trial.drag === null
                  ? 'Its simulation never settled'
                  : `${trial.drag.toFixed(1)} counts of drag on the coarse mesh`}
              </p>
            ) : (
              <>
                <p>Air pressure on the wing, from its simulation</p>
                <p className="scale">Suction <span /> Push</p>
              </>
            )}
          </div>
        </section>
        <SearchReplay
          key={search}
          title={`${data.wings[search].name}: drag of each wing it simulated`}
          steps={steps}
          chosenFrom={data.searches[search].chosen_from}
          step={step}
          onStep={show}
        />
      </div>
      <div className="side">
        <section className="results" aria-label="Results">
          <h2>Results</h2>
          <WingTable data={data} chosen={chosen === 'plain' ? 'ai' : chosen} />
        </section>
        <section aria-label="Slice">
          <h2>Slice through the wing</h2>
          <label className="slice">
            <span>How far out to the tip</span>
            <span className="value">{(100 * place).toFixed(0)}%</span>
            <input
              type="range"
              min={0}
              max={last}
              value={slice}
              style={{ '--filled': `${(100 * slice) / last}%` } as React.CSSProperties}
              onChange={(event) => setPicked(event.target.valueAsNumber)}
            />
          </label>
          <SliceChart plain={plain} other={other} row={slice} />
          <p>
            {trial
              ? 'Pressures were only kept for the finished wings, so this shows the shape alone.'
              : 'Thick lines are the top of the wing, thin lines the underside. A sudden fall in suction on top is a shock wave, which adds drag.'}
          </p>
        </section>
      </div>
    </div>
  )
}

/** Drag of the plain wing and a new one, in each simulation that both went through. */
function WingTable({ data, chosen }: { data: Wings; chosen: SearchKey }) {
  const { plain } = data.wings
  const wing = data.wings[chosen]
  const checks = Object.keys(CHECKS).filter((check) => check in wing.drag && check in plain.drag)
  return (
    <>
      <table className="wings">
        <thead>
          <tr>
            <td />
            <th scope="col">Plain wing</th>
            <th scope="col">{wing.name}</th>
            <th scope="col">Saved</th>
          </tr>
        </thead>
        <tbody>
          {checks.map((check) => (
            <tr key={check}>
              <th scope="row">{CHECKS[check]}</th>
              <td>{plain.drag[check].toFixed(1)}</td>
              <td>{wing.drag[check].toFixed(1)}</td>
              <td>{(100 * (1 - wing.drag[check] / plain.drag[check])).toFixed(0)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        Drag in counts, simulated in SU2 at {data.speed} times the speed of sound. The other method solves the
        same flow in a different way, as a check. Friction is left out, so
        the saving on total drag would be smaller.
      </p>
    </>
  )
}
