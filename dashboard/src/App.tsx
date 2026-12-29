import { useEffect, useMemo, useState, type ComponentType } from 'react'
import type { Airflow } from './airflow'
import * as server from './api'
import { pickSizes, SIZES } from './api'
import type { Car, Drawing, Improvement, Placing, Prediction, Size, Sizes, Start, Upload } from './api'
import type { Backend } from './backend'
import { Chat } from './Chat'
import { ExploreChart } from './ExploreChart'
import { RecordedChat } from './Recorded'
import { GuessResults, Results } from './Results'
import { Sliders } from './Sliders'
import { YourFile } from './YourFile'

type Props = {
  view: ComponentType<{ prediction: Drawing; air?: Airflow }>
  backend?: Backend
}

const message = (error: unknown) => (error instanceof Error ? error.message : String(error))

const middle = (start: Start) =>
  Object.fromEntries(SIZES.map((size) => [size, start.limits[size].median])) as Sizes

/** The simulated car most like this design, out of the ones whose airflow is available. */
function closestWithAir(start: Start, sizes: Sizes) {
  const gap = (car: Car) =>
    SIZES.reduce((sum, size) => {
      const { min, max } = start.limits[size]
      return sum + ((car[size] - sizes[size]) / (max - min)) ** 2
    }, 0)
  return start.cars
    .filter((car) => start.airflow_cars!.includes(car.run))
    .reduce((best, car) => (gap(car) < gap(best) ? car : best))
}

export function App({ view: View, backend = server }: Props) {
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
    backend.getStart()
      .then((reply) => {
        setStart(reply)
        setSizes(middle(reply))
      })
      .catch((error) => setProblem(message(error)))
  }, [backend])

  // Ask for a new prediction whenever a slider moves, and drop the one it replaces
  useEffect(() => {
    if (!sizes) return
    const request = new AbortController()
    backend.getPrediction(sizes, request.signal)
      .then((reply) => {
        setPrediction(reply)
        setProblem(undefined)
      })
      .catch((error) => {
        if (!request.signal.aborted) setProblem(message(error))
      })
    return () => request.abort()
  }, [backend, sizes])

  // On the public page the pressure takes a second or so longer than the drag. Until it comes,
  // the last colours stay on the car, which works because every car has the same triangles
  const [colours, setColours] = useState<{ sizes: Sizes; pressure: number[] }>()
  const [colourProblem, setColourProblem] = useState<string>()
  useEffect(() => {
    if (!sizes || !backend.getPressure) return
    const request = new AbortController()
    backend.getPressure(sizes, request.signal)
      .then((pressure) => {
        setColours({ sizes, pressure })
        setColourProblem(undefined)
      })
      .catch((error) => {
        if (!request.signal.aborted) setColourProblem(message(error))
      })
    return () => request.abort()
  }, [backend, sizes])

  useEffect(() => {
    setAirProblem(undefined)
    if (!airCar || !start) return
    const request = new AbortController()
    backend.getAirflow(airCar.run, start.airflow_grid, request.signal)
      .then(setAir)
      .catch((error) => {
        if (request.signal.aborted) return
        setAirCar(undefined)
        setAirProblem(`The airflow of car ${airCar.run} is not available: ${message(error)}.`)
      })
    return () => request.abort()
  }, [backend, airCar, start])

  // The design to improve while the search runs, then what it found
  const [improving, setImproving] = useState<Sizes>()
  const [improvement, setImprovement] = useState<Improvement>()
  const [searchProblem, setSearchProblem] = useState<string>()

  useEffect(() => {
    if (!improving) return
    const request = new AbortController()
    backend.getImprovement(improving, request.signal)
      .then((reply) => {
        if (request.signal.aborted) return
        setSizes(reply.sizes)
        setImprovement(reply)
        setImproving(undefined)
      })
      .catch((error) => {
        if (request.signal.aborted) return
        setSearchProblem(message(error))
        setImproving(undefined)
      })
    return () => request.abort()
  }, [backend, improving])

  useEffect(() => {
    if (!asked) return
    const request = new AbortController()
    backend.sendFile(asked.file, request.signal, asked.placing)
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
  }, [backend, asked])

  const coloured = useMemo(
    () => (prediction && colours ? { ...prediction, pressure: colours.pressure } : prediction),
    [prediction, colours],
  )

  if (!start || !sizes) {
    return (
      <main className="waiting">
        {problem ? (
          <p role="alert">
            Could not load the cars: {problem}. {backend.help}
          </p>
        ) : (
          <p>Loading the simulated cars</p>
        )}
      </main>
    )
  }

  /** Forget everything that was about the previous shape. */
  const startAfresh = () => {
    setImproving(undefined)
    setImprovement(undefined)
    setSearchProblem(undefined)
    setAsked(undefined)
    setUpload(undefined)
    setFileProblem(undefined)
  }
  const change = (size: Size, value: number) => {
    startAfresh()
    setSizes({ ...sizes, [size]: value })
    setAirCar(undefined)
  }
  const load = (car: Car) => {
    startAfresh()
    setSizes(pickSizes(car))
    if (airCar) setAirCar(start.airflow_cars?.includes(car.run) === false ? undefined : car)
  }
  const showAir = () => {
    startAfresh()
    setSizes(pickSizes(airReady!))
    setAirCar(airReady)
  }
  const guess = upload?.guess ?? undefined
  const shown: Drawing | undefined = guess ?? coloured
  const waitingForColours = !guess && backend.getPressure !== undefined && colours?.sizes !== sizes
  const airReady = start.airflow_cars
    ? closestWithAir(start, sizes)
    : start.cars.find((car) => car.run === prediction?.closest_car)
  const shownAir = air?.run === airCar?.run ? air : undefined

  return (
    <div className="app">
      <Sliders
        limits={start.limits}
        sizes={sizes}
        slantAngle={prediction?.slant_angle}
        onChange={change}
        improving={improving !== undefined}
        improvement={improvement}
        problem={searchProblem}
        onImprove={() => {
          startAfresh()
          setAirCar(undefined)
          setImproving(sizes)
        }}
        onReset={() => {
          startAfresh()
          setSizes(middle(start))
          setAirCar(undefined)
        }}
      >
        <YourFile
          sizes={sizes}
          name={asked?.file.name}
          upload={upload}
          loading={asked !== undefined && asked !== answered}
          problem={fileProblem}
          onChoose={(file) => {
            startAfresh()
            setAsked({ file })
          }}
          onPlace={(placing) => asked && setAsked({ ...asked, placing })}
          onRemove={startAfresh}
          onSaveStl={backend.saveStl && (() => backend.saveStl!(sizes))}
        />
      </Sliders>
      <div className="centre">
        <section className="view" aria-label="3D view">
          {shown && <View prediction={shown} air={shownAir} />}
          {prediction && !guess && (
            <div className="air">
              <button type="button" onClick={airCar ? () => setAirCar(undefined) : showAir}>
                {airCar ? 'Hide airflow' : `Show airflow of car ${airReady!.run}`}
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
          {(shown?.pressure || waitingForColours) && !shownAir && (
            <div className="pressure">
              <p>Air pressure on the car, predicted by the 3D network</p>
              <p className="scale">Suction <span /> Push</p>
              {start.pressure_error !== null && !guess && (
                <p>
                  {colourProblem && !problem
                    ? `The colours are not available: ${colourProblem}.`
                    : waitingForColours && !problem
                      ? 'Working out the pressure on this shape.'
                      : `On random cars it had not seen, it was typically off by ${(start.pressure_error * 100).toFixed(0)}%.`}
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
        {start.recorded ? (
          <RecordedChat answers={start.recorded} />
        ) : guess ? (
          <p className="chat">
            The copilot only knows designs made with the sliders. Remove your file to use it.
          </p>
        ) : (
          <Chat
            sizes={sizes}
            onShow={(found) => {
              startAfresh()
              setSizes(found)
              setAirCar(undefined)
            }}
          />
        )}
      </div>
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
