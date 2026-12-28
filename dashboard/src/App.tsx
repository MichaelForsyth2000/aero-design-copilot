import { useEffect, useState, type ComponentType } from 'react'
import type { Airflow } from './airflow'
import { getAirflow, getPrediction, getStart, pickSizes, sendFile, SIZES } from './api'
import type { Car, Drawing, Placing, Prediction, Size, Sizes, Start, Upload } from './api'
import { ExploreChart } from './ExploreChart'
import { GuessResults, Results } from './Results'
import { Sliders } from './Sliders'
import { YourFile } from './YourFile'

type Props = { view: ComponentType<{ prediction: Drawing; air?: Airflow }> }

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

  // The file being asked about, and the answer once it arrives
  const [asked, setAsked] = useState<{ file: File; placing?: Placing }>()
  const [upload, setUpload] = useState<Upload>()
  const [answered, setAnswered] = useState<typeof asked>()
  const [fileProblem, setFileProblem] = useState<string>()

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

  useEffect(() => {
    if (!asked) return
    const request = new AbortController()
    sendFile(asked.file, request.signal, asked.placing)
      .then((reply) => {
        if (request.signal.aborted) return
        setUpload(reply)
        setAnswered(asked)
        setAirCar(undefined)
        if (reply.sizes) setSizes(reply.sizes)
      })
      .catch((error) => {
        if (request.signal.aborted) return
        setAsked(undefined)
        setUpload(undefined)
        setFileProblem(message(error))
      })
    return () => request.abort()
  }, [asked])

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

  const removeFile = () => {
    setAsked(undefined)
    setUpload(undefined)
    setFileProblem(undefined)
  }
  const change = (size: Size, value: number) => {
    removeFile()
    setSizes({ ...sizes, [size]: value })
    setAirCar(undefined)
  }
  const load = (car: Car) => {
    removeFile()
    setSizes(pickSizes(car))
    if (airCar) setAirCar(car)
  }
  const showAir = () => {
    removeFile()
    const car = start.cars.find((car) => car.run === prediction?.closest_car)!
    setSizes(pickSizes(car))
    setAirCar(car)
  }
  const guess = upload?.guess ?? undefined
  const shown: Drawing | undefined = guess ?? prediction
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
          removeFile()
          setSizes(middle(start))
          setAirCar(undefined)
        }}
      >
        <YourFile
          name={asked?.file.name}
          upload={upload}
          loading={asked !== undefined && asked !== answered}
          problem={fileProblem}
          onChoose={(file) => {
            removeFile()
            setAsked({ file })
          }}
          onPlace={(placing) => asked && setAsked({ ...asked, placing })}
          onRemove={removeFile}
        />
      </Sliders>
      <section className="view" aria-label="3D view">
        {shown && <View prediction={shown} air={shownAir} />}
        {prediction && !guess && (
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
        {shown?.pressure && !shownAir && (
          <div className="pressure">
            <p>Air pressure on the car, predicted by the 3D network</p>
            <p className="scale">Suction <span /> Push</p>
            {start.pressure_error !== null && !guess && (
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
        {guess ? (
          <GuessResults guess={guess} />
        ) : (
          prediction && <Results prediction={prediction} start={start} />
        )}
        {prediction && (
          <ExploreChart
            cars={start.cars}
            design={guess ? undefined : { ...sizes, ...prediction }}
            onPick={load}
          />
        )}
      </div>
    </div>
  )
}
