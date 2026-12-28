import { Grid, OrbitControls } from '@react-three/drei'
import { Canvas, useThree } from '@react-three/fiber'
import { useEffect, useMemo } from 'react'
import {
  BufferAttribute, BufferGeometry, Color, Shape, SRGBColorSpace, Vector2, type EventDispatcher, type Vector3,
} from 'three'
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js'
import type { Airflow } from './airflow'
import { AirflowSlice } from './AirflowSlice'
import type { Drawing } from './api'
import { pressureColour } from './pressure'

const UPRIGHT: [number, number, number] = [-Math.PI / 2, 0, 0]

function CarBody({ prediction, plain }: { prediction: Drawing; plain: boolean }) {
  const shape = useMemo(() => {
    const geometry = new BufferGeometry()
    geometry.setAttribute('position', new BufferAttribute(new Float32Array(prediction.vertices), 3))
    geometry.setIndex(prediction.triangles)
    // Smooth over the rounded nose, but keep the real edges sharp
    const smooth = toCreasedNormals(geometry, Math.PI / 7)
    geometry.dispose()
    if (prediction.pressure) {
      // The smoothed shape keeps the triangle order, so corner i still matches pressure i
      const colours = new Float32Array(prediction.pressure.length * 3)
      const colour = new Color()
      prediction.pressure.forEach((pressure, i) => {
        const [red, green, blue] = pressureColour(pressure)
        colour.setRGB(red / 255, green / 255, blue / 255, SRGBColorSpace).toArray(colours, i * 3)
      })
      smooth.setAttribute('color', new BufferAttribute(colours, 3))
    }
    return smooth
  }, [prediction])
  useEffect(() => () => shape.dispose(), [shape])
  const coloured = !plain && prediction.pressure !== null

  return (
    // The simulations have z pointing up and three.js has y, so tip the car over
    <mesh geometry={shape} rotation={UPRIGHT} castShadow>
      <meshStandardMaterial
        key={String(coloured)}
        vertexColors={coloured}
        color={coloured ? '#ffffff' : '#b9c4d0'}
        roughness={coloured ? 0.8 : 0.42}
        metalness={coloured ? 0 : 0.15}
      />
    </mesh>
  )
}

type Place = [number, number, number]
const CORNER: { from: Place; to: Place } = { from: [-1.95, 1.05, 1.75], to: [0, 0.17, 0] }
const SIDE: { from: Place; to: Place } = { from: [0, 0.95, 4.1], to: [0.15, 0.28, 0] }

/** Look from the side while the airflow is on, then go back to the corner view. */
function Viewpoint({ from, to }: { from: Place; to: Place }) {
  const camera = useThree((state) => state.camera)
  const controls = useThree((state) => state.controls) as
    | (EventDispatcher & { target: Vector3; update: () => void })
    | null
  useEffect(() => {
    if (!controls) return
    camera.position.set(...from)
    controls.target.set(...to)
    controls.update()
  }, [camera, controls, from, to])
  return null
}

/** A flat arrow on the road in front of the car, pointing the way the air blows. */
const ARROW = new Shape(
  [[0, 0.015], [0.12, 0.015], [0.12, 0.045], [0.2, 0], [0.12, -0.045], [0.12, -0.015], [0, -0.015]]
    .map(([x, y]) => new Vector2(x, y)),
)

type Props = { prediction: Drawing; air?: Airflow }

export function CarView({ prediction, air }: Props) {
  const nose = useMemo(
    () => prediction.vertices.reduce((least, x, i) => (i % 3 ? least : Math.min(least, x)), 0),
    [prediction],
  )
  return (
    <>
      <Canvas camera={{ position: CORNER.from, fov: 32 }} dpr={[1, 2]} shadows="percentage" frameloop={air ? 'always' : 'demand'}>
        <color attach="background" args={['#e9edf1']} />
        <hemisphereLight args={['#ffffff', '#9aa5b1', 1.6]} />
        <directionalLight position={[-1.2, 4, -1.4]} intensity={1.6} castShadow shadow-mapSize={[2048, 2048]} shadow-radius={6}>
          <orthographicCamera attach="shadow-camera" args={[-1, 1, 1, -1, 1, 7]} />
        </directionalLight>
        <directionalLight position={[-2, 2, 4]} intensity={1.6} />
        {/* The tail is at 0, so move the car along by half its length to centre it */}
        <group position={[-nose / 2, 0, 0]}>
          {/* Blue means slow air on the slice, so the car goes plain while that is showing */}
          <CarBody prediction={prediction} plain={air !== undefined} />
          {air && <AirflowSlice air={air} />}
          <mesh rotation={UPRIGHT} position={[nose - 0.27, 0.002, 0]}>
            <shapeGeometry args={[ARROW]} />
            <meshBasicMaterial color="#5c6670" />
          </mesh>
        </group>
        <mesh rotation={UPRIGHT} position={[0, 0.001, 0]} receiveShadow>
          <planeGeometry args={[4, 4]} />
          <shadowMaterial opacity={0.22} />
        </mesh>
        <Grid
          args={[8, 8]}
          cellSize={0.1}
          cellColor="#d3dae1"
          sectionSize={0.5}
          sectionColor="#bcc6d0"
          fadeDistance={6}
          infiniteGrid
        />
        <OrbitControls makeDefault minDistance={1.2} maxDistance={6} maxPolarAngle={1.52} />
        <Viewpoint {...(air ? SIDE : CORNER)} />
      </Canvas>
      <p className="hint">Drag to turn, scroll to zoom. The arrow shows which way the air blows.</p>
    </>
  )
}
