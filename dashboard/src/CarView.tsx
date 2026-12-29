import { Grid, OrbitControls } from '@react-three/drei'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import {
  BufferAttribute, BufferGeometry, Color, SRGBColorSpace, type EventDispatcher, type Group, type Vector3,
} from 'three'
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js'
import type { Airflow } from './airflow'
import { AirflowSlice } from './AirflowSlice'
import { Arrow } from './Arrow'
import type { Drawing } from './api'
import { pressureColour } from './pressure'

const UPRIGHT: [number, number, number] = [-Math.PI / 2, 0, 0]

const PLAIN = new Color('#b9c4d0')
const SECONDS = 0.5
const BIG_CHANGE = 0.03 // metres; a slider moves the shape less than this at a time
const still = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Three numbers for every triangle corner, for each of these. */
type Look = { position: Float32Array; normal: Float32Array; color: Float32Array; nose: number }
const PARTS = ['position', 'normal', 'color'] as const

function lookOf({ vertices, triangles, pressure }: Drawing, plain: boolean): Look {
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(vertices), 3))
  geometry.setIndex(triangles)
  // Smooth over the rounded nose, but keep the real edges sharp
  const smooth = toCreasedNormals(geometry, Math.PI / 7)
  const position = new Float32Array(smooth.attributes.position.array)
  const normal = new Float32Array(smooth.attributes.normal.array)
  geometry.dispose()
  smooth.dispose()

  const color = new Float32Array(position.length)
  const shade = new Color()
  for (let corner = 0; corner < triangles.length; corner++) {
    // The smoothed shape keeps the triangle order, so corner i still matches pressure i
    if (pressure && !plain) {
      const [red, green, blue] = pressureColour(pressure[corner])
      shade.setRGB(red / 255, green / 255, blue / 255, SRGBColorSpace)
    } else shade.copy(PLAIN)
    shade.toArray(color, corner * 3)
  }
  const nose = vertices.reduce((least, x, i) => (i % 3 ? least : Math.min(least, x)), 0)
  // The tail is at 0, so move the car along by half its length to centre it
  for (let i = 0; i < position.length; i += 3) position[i] -= nose / 2
  return { position, normal, color, nose }
}

/** The car and the arrow in front of it. A new design glides in, so it is easy to see what changed. */
function CarBody({ prediction, plain }: { prediction: Drawing; plain: boolean }) {
  const invalidate = useThree((state) => state.invalidate)
  const target = useMemo(() => lookOf(prediction, plain), [prediction, plain])
  const corners = target.position.length
  const arrow = useRef<Group>(null)
  const geometry = useMemo(() => {
    const geometry = new BufferGeometry()
    for (const part of PARTS) geometry.setAttribute(part, new BufferAttribute(new Float32Array(corners), 3))
    return geometry
  }, [corners])
  useEffect(() => () => geometry.dispose(), [geometry])

  // Where the glide began, and how far it has got. A new one starts from whatever is on the screen
  const glide = useRef<{ of: BufferGeometry; from: Look; to: Look; now: Look; done: number }>(undefined)
  const move = (share: number) => {
    const { from, to, now } = glide.current!
    for (const part of PARTS) {
      for (let i = 0; i < corners; i++) now[part][i] = from[part][i] + (to[part][i] - from[part][i]) * share
      geometry.attributes[part].needsUpdate = true
    }
    now.nose = from.nose + (to.nose - from.nose) * share
    arrow.current?.position.setX(now.nose / 2 - 0.27)
    geometry.computeBoundingSphere()
  }

  useLayoutEffect(() => {
    // A file has different triangles, so there is nothing to glide between
    const before = glide.current?.of === geometry ? glide.current.now : undefined
    const now = Object.fromEntries(PARTS.map((part) => [part, geometry.attributes[part].array])) as unknown as Look
    if (!before || still()) {
      glide.current = { of: geometry, from: target, to: target, now, done: 1 }
      move(1)
    } else {
      const from: Look = { ...target, color: before.color.slice() }
      // Follow a slider straight away and only fade the colours
      if (before.position.some((value, i) => Math.abs(value - target.position[i]) > BIG_CHANGE)) {
        Object.assign(from, {
          position: before.position.slice(), normal: before.normal.slice(), nose: before.nose,
        })
      }
      glide.current = { of: geometry, from, to: target, now, done: 0 }
      move(0)
    }
    invalidate()
  }, [target, geometry])

  useFrame((_, seconds) => {
    if (!glide.current || glide.current.done >= 1) return
    // The first frame after a rest reports a long wait, so never jump far
    glide.current.done = Math.min(glide.current.done + Math.min(seconds, 0.05) / SECONDS, 1)
    move(1 - (1 - glide.current.done) ** 3)
    invalidate()
  })
  const coloured = !plain && prediction.pressure !== null

  return (
    // The simulations have z pointing up and three.js has y, so tip the car over
    <group rotation={UPRIGHT}>
      <mesh geometry={geometry} castShadow>
        <meshStandardMaterial vertexColors roughness={coloured ? 0.8 : 0.42} metalness={coloured ? 0 : 0.15} />
      </mesh>
      <group ref={arrow}><Arrow position={[0, 0, 0.002]} /></group>
    </group>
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
        {/* Blue means slow air on the slice, so the car goes plain while that is showing */}
        <CarBody prediction={prediction} plain={air !== undefined} />
        {/* The slice has the tail at 0, so move it along by half the length of its car */}
        {air && <group position={[-nose / 2, 0, 0]}><AirflowSlice air={air} /></group>}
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
