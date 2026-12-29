import { OrbitControls } from '@react-three/drei'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef } from 'react'
import { BufferAttribute, BufferGeometry, Color, DoubleSide, SRGBColorSpace } from 'three'
import { Arrow } from './Arrow'
import { pressureColour } from './pressure'
import type { Grid } from './wings'

const SCALE = 1e-4 // a 34 m wing becomes 3.4 units wide
const SECONDS = 0.6
const PLAIN = [185, 196, 208]
const still = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

export type ShownWing = { grid: Grid; pressure?: number[][] }

/** Two triangles for every square of a grid of points. */
export function gridTriangles(rows: number, columns: number): number[] {
  const triangles: number[] = []
  for (let row = 0; row < rows - 1; row++) {
    for (let column = 0; column < columns - 1; column++) {
      const a = row * columns + column
      const b = a + columns
      triangles.push(a, b + 1, b, a, a + 1, b + 1)
    }
  }
  return triangles
}

type Arrays = { position: Float32Array; colour: Float32Array }

function toArrays({ grid, pressure }: ShownWing, y: number[]): Arrays {
  const columns = grid.x[0].length
  const position = new Float32Array(y.length * columns * 3)
  const colour = new Float32Array(position.length)
  const shade = new Color()
  y.forEach((across, row) => {
    for (let column = 0; column < columns; column++) {
      const start = (row * columns + column) * 3
      position.set([grid.x[row][column] * SCALE, across * SCALE, grid.z[row][column] * SCALE], start)
      const [red, green, blue] = pressure ? pressureColour(pressure[row][column]) : PLAIN
      shade.setRGB(red / 255, green / 255, blue / 255, SRGBColorSpace).toArray(colour, start)
    }
  })
  return { position, colour }
}

/** Half the wing and its reflection. It glides from one shape to the next, so changes are easy to see. */
function Halves({ shown, y, slice }: { shown: ShownWing; y: number[]; slice: number }) {
  const invalidate = useThree((state) => state.invalidate)
  const columns = shown.grid.x[0].length
  const target = useMemo(() => toArrays(shown, y), [shown, y])

  const { surface, ring } = useMemo(() => {
    const surface = new BufferGeometry()
    surface.setAttribute('position', new BufferAttribute(new Float32Array(y.length * columns * 3), 3))
    surface.setAttribute('color', new BufferAttribute(new Float32Array(y.length * columns * 3), 3))
    surface.setIndex(gridTriangles(y.length, columns))
    const ring = new BufferGeometry()
    ring.setAttribute('position', new BufferAttribute(new Float32Array(columns * 3), 3))
    return { surface, ring }
  }, [y, columns])
  useEffect(
    () => () => {
      surface.dispose()
      ring.dispose()
    },
    [surface, ring],
  )

  // Where the glide began, and how far it has got. A new one starts from whatever is on the screen
  const glide = useRef<{ from: Arrays; to: Arrays; done: number }>(undefined)
  const move = (share: number) => {
    const { from, to } = glide.current!
    const position = surface.attributes.position as BufferAttribute
    const colour = surface.attributes.color as BufferAttribute
    for (let i = 0; i < position.array.length; i++) {
      position.array[i] = from.position[i] + (to.position[i] - from.position[i]) * share
      colour.array[i] = from.colour[i] + (to.colour[i] - from.colour[i]) * share
    }
    position.needsUpdate = colour.needsUpdate = true
    surface.computeVertexNormals()
    surface.computeBoundingSphere()
  }
  const drawRing = () => {
    const start = slice * columns * 3
    const line = ring.attributes.position as BufferAttribute
    line.array.set(surface.attributes.position.array.subarray(start, start + columns * 3))
    line.needsUpdate = true
    ring.computeBoundingSphere()
  }

  useEffect(() => {
    const first = glide.current === undefined
    const from = {
      position: new Float32Array(surface.attributes.position.array),
      colour: new Float32Array(surface.attributes.color.array),
    }
    const jump = first || still()
    glide.current = { from, to: target, done: jump ? 1 : 0 }
    if (jump) move(1)
    drawRing()
    invalidate()
  }, [target, surface])
  useEffect(() => {
    drawRing()
    invalidate()
  }, [slice, surface])

  useFrame((_, seconds) => {
    if (!glide.current || glide.current.done >= 1) return
    // The first frame after a rest reports a long wait, so never jump far
    glide.current.done = Math.min(glide.current.done + Math.min(seconds, 0.05) / SECONDS, 1)
    move(1 - (1 - glide.current.done) ** 3)
    drawRing()
    invalidate()
  })

  return (
    <>
      {[1, -1].map((side) => (
        <mesh key={side} geometry={surface} scale={[1, side, 1]} frustumCulled={false}>
          <meshStandardMaterial
            vertexColors side={DoubleSide} roughness={0.75}
            polygonOffset polygonOffsetFactor={1} polygonOffsetUnits={1}
          />
        </mesh>
      ))}
      <lineLoop geometry={ring} frustumCulled={false}>
        <lineBasicMaterial color="#191919" />
      </lineLoop>
    </>
  )
}

export type WingViewProps = { shown: ShownWing; y: number[]; slice: number }

// A phone held upright is narrow, so stand further back to fit both wing tips in
const FROM = [-3.6, 3.9, 1.5].map((x) => x * (window.innerWidth < 700 ? 1.55 : 1)) as [number, number, number]

export function WingView(props: WingViewProps) {
  return (
    <>
      <Canvas camera={{ position: FROM, fov: 32 }} dpr={[1, 2]} frameloop="demand">
        <color attach="background" args={['#e9edf1']} />
        <hemisphereLight args={['#ffffff', '#9aa5b1', 2]} />
        <directionalLight position={[-2, 5, -2]} intensity={1.5} />
        <group rotation={[-Math.PI / 2, 0, 0]} position={[-0.4, 0, 0]}>
          <Halves {...props} />
          <Arrow position={[-0.7, 0, 0]} scale={1.8} />
        </group>
        <OrbitControls makeDefault minDistance={0.8} maxDistance={10} />
      </Canvas>
      <p className="hint">Drag to turn, scroll to zoom. The arrow shows which way the air blows.</p>
    </>
  )
}
