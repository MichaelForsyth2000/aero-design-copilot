import { Shape, Vector2 } from 'three'

const ARROW = new Shape(
  [[0, 0.015], [0.12, 0.015], [0.12, 0.045], [0.2, 0], [0.12, -0.045], [0.12, -0.015], [0, -0.015]]
    .map(([x, y]) => new Vector2(x, y)),
)

type Props = { position: [number, number, number]; scale?: number }

/** A flat arrow that points the way the air blows. */
export function Arrow({ position, scale = 1 }: Props) {
  return (
    <mesh position={position} scale={scale}>
      <shapeGeometry args={[ARROW]} />
      <meshBasicMaterial color="#5c6670" side={2} />
    </mesh>
  )
}
