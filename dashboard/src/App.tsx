import { useEffect, useState, type ComponentType } from 'react'
import type { Airflow } from './airflow'
import { getAirflow, getPrediction, getStart, pickSizes, SIZES } from './api'
import type { Car, Prediction, Size, Sizes, Start } from './api'
import { ExploreChart } from './ExploreChart'
import { Results } from './Results'
import { Sliders } from './Sliders'

type Props = { view: ComponentType<{ prediction: Prediction; air?: Airflow }> }

const message = (error: unknown) => (error instanceof Error ? error.message : String(error))

const middle = (start: Start) =>
  Object.fromEntries(SIZES.map((size) => [size, start.limits[size].median])) as Sizes

export function App({ view: View }: Props) {
  const [start, setStart] = useState<Start>()
  const [sizes, setSizes] = useState<Sizes>()
  const [prediction, setPrediction] = useState<Prediction>()
  const [problem, setProblem] = useState<string>()
  // Real airflow only exists for simulated cars, so it goes away once a slider moves
  const [airCar, setAirCar] = useState<Car>()
  const [air, setAir] = useState<Airflow>()
  const [airProblem, setAirProblem] = useState<string>()

  useEffect(() => {
    getStart()
      .then((reply) => {
        setStart(reply)
        setSizes(middle(reply))
      })
      .catch((error) => setProblem(message(error)))
  }, [])

  // Ask for a new prediction whenever a slider moves, and drop the one it replaces
  useEffect(() => {
    if (!sizes) return
    const request = new AbortController()
    getPrediction(sizes, request.signal)
      .then((reply) => {
        setPrediction(reply)
        setProblem(undefined)
      })
      .catch((error) => {
        if (!request.signal.aborted) setProblem(message(error))
      })
    return () => request.abort()
  }, [sizes])

  useEffect(() => {
    setAirProblem(undefined)
    if (!airCar || !start) return
    const request = new AbortController()
    getAirflow(airCar.run, start.airflow_grid, request.signal)
      .then(setAir)
      .catch((error) => {
        if (request.signal.aborted) return
        setAirCar(undefined)
        setAirProblem(`The airflow of car ${airCar.run} is not available: ${message(error)}.`)
      })
    return () => request.abort()
  }, [airCar, start])

  if (!start || !sizes) {
    return (
      <main className="waiting">
        <h1>Aero design copilot</h1>
        {problem ? (
          <p role="alert">
            Could not load the cars: {problem}. Start the Python server, then reload this page.
          </p>
        ) : (
          <p>Loading the simulated cars</p>
        )}
      </main>
    )
  }

  const change = (size: Size, value: number) => {
    setSizes({ ...sizes, [size]: value })
    setAirCar(undefined)
  }
  const load = (car: Car) => {
    setSizes(pickSizes(car))
    if (airCar) setAirCar(car)
  }
  const showAir = () => {
    const car = start.cars.find((car) => car.run === prediction?.closest_car)!
    setSizes(pickSizes(car))
    setAirCar(car)
  }
  const shownAir = air?.run === airCar?.run ? air : undefined

  return (
    <div className="app">
      <header>
        <h1>Aero design copilot</h1>
        <p>Car body, {start.cars.length} simulated designs</p>
      </header>
      <Sliders
        limits={start.limits}
        sizes={sizes}
        slantAngle={prediction?.slant_angle}
        onChange={change}
        onReset={() => {
          setSizes(middle(start))
          setAirCar(undefined)
        }}
      />
      <section className="view" aria-label="3D view">
        {prediction && <View prediction={prediction} air={shownAir} />}
        {prediction && (
          <div className="air">
            <button type="button" onClick={airCar ? () => setAirCar(undefined) : showAir}>
              {airCar ? 'Hide airflow' : `Show airflow of car ${prediction.closest_car}`}
            </button>
            {airCar && !shownAir && <p>Loading the airflow of car {airCar.run}</p>}
            {airProblem && <p role="alert">{airProblem}</p>}
            {shownAir && (
              <>
                <p>Average airflow through the middle of car {shownAir.run}, from its simulation</p>
                <p className="scale speeds">Still air <span /> Full speed</p>
              </>
            )}
          </div>
        )}
        {prediction?.pressure && !shownAir && (
          <div className="pressure">
            <p>Air pressure on the car, predicted by the 3D network</p>
            <p className="scale">Suction <span /> Push</p>
            {start.pressure_error !== null && (
              <p>
                On random cars it had not seen, it was typically off by{' '}
                {(start.pressure_error * 100).toFixed(0)}%.
              </p>
            )}
          </div>
        )}
        {problem && (
          <p className="problem" role="alert">
            This design could not be predicted: {problem}. The last good one is still shown.
          </p>
        )}
      </section>
      <div className="side">
        {prediction && <Results prediction={prediction} start={start} />}
        {prediction && (
          <ExploreChart
            cars={start.cars}
            design={{ ...sizes, ...prediction }}
            onPick={load}
          />
        )}
      </div>
    </div>
  )
}
