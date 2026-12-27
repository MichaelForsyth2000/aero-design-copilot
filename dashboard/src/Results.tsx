import type { Prediction, Start } from './api'

type Props = { prediction: Prediction; start: Start }

export function Results({ prediction, start }: Props) {
  const closest = start.cars.find((car) => car.run === prediction.closest_car)!
  const error = start.typical_error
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
          <tr>
            <th scope="row">Drag coefficient</th>
            <td>{prediction.cd.toFixed(3)}</td>
            <td>{closest.cd.toFixed(3)}</td>
          </tr>
          <tr>
            <th scope="row">Lift coefficient</th>
            <td>{prediction.cl.toFixed(3)}</td>
            <td>{closest.cl.toFixed(3)}</td>
          </tr>
        </tbody>
      </table>
      {error && (
        <p>
          On random cars it had not seen, the model was typically off by {error.cd.toPrecision(2)} for
          drag and {error.cl.toPrecision(2)} for lift.
        </p>
      )}
    </section>
  )
}
