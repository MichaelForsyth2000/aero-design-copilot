import type { Guess, Prediction, Start } from './api'

const percent = (share: number) => `${(share * 100).toFixed(0)}%`

type Props = { prediction: Prediction; start: Start }

export function Results({ prediction, start }: Props) {
  const closest = start.cars.find((car) => car.run === prediction.closest_car)!
  const check = start.range_check
  const rows = [
    { name: 'Drag coefficient', target: 'cd', range: prediction.cd_range },
    { name: 'Lift coefficient', target: 'cl', range: prediction.cl_range },
  ] as const
  return (
    <section className="results" aria-label="Results">
      <h2>Results</h2>
      <table>
        <thead>
          <tr>
            <td />
            <th scope="col">This design, predicted</th>
            <th scope="col">Closest car {closest.run}, simulated</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ name, target, range: [low, high] }) => (
            <tr key={target}>
              <th scope="row">{name}</th>
              <td>
                <span>{prediction[target].toFixed(3)}</span>
                <span className="range">{low.toFixed(3)} to {high.toFixed(3)}</span>
              </td>
              <td>{closest[target].toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {prediction.unusual && (
        <p className="warning" role="status">
          Few simulated cars are shaped like this one, so trust the prediction less.
        </p>
      )}
      <p>
        Each range aims to hold the simulated value 9 times out of 10.
        {check && (
          <>
            {' '}For drag on cars it had not seen, it did so for {percent(check['Random cars'])} of
            random cars but only {percent(check['Highest-drag cars'])} of the highest-drag ones.
          </>
        )}
      </p>
    </section>
  )
}

export function GuessResults({ guess }: { guess: Guess }) {
  return (
    <section className="results" aria-label="Results">
      <h2>Results</h2>
      <p className="warning" role="status">
        This shape is not like the simulated cars: {guess.reason}. Treat these numbers as a rough
        guess. They have no error range, because there was nothing like it to test on.
      </p>
      <table>
        <thead>
          <tr>
            <td />
            <th scope="col">Your file, rough guess</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Drag coefficient</th>
            <td>{guess.cd.toFixed(2)}</td>
          </tr>
          <tr>
            <th scope="row">Lift coefficient</th>
            <td>{guess.cl.toFixed(2)}</td>
          </tr>
        </tbody>
      </table>
    </section>
  )
}
