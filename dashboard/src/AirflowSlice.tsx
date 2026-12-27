import { useFrame } from '@react-three/fiber'
import { useEffect, useMemo } from 'react'
import {
  BufferAttribute, BufferGeometry, Color, DataTexture, DoubleSide, LinearFilter, ShaderMaterial,
  SRGBColorSpace,
} from 'three'
import { buildStreaks, paintSpeed, type Airflow } from './airflow'

const LOOP = 2.5 // seconds a streak lives, which matches the speed of the simulated air
const still = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

const makeStreakMaterial = () =>
  new ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: DoubleSide,
    uniforms: {
      time: { value: 0 },
      tail: { value: still() ? 0.35 : 0.14 },
      colour: { value: new Color('#10243f') },
    },
    vertexShader: `
      attribute float age;
      attribute float start;
      uniform float time;
      varying float behind;
      void main() {
        behind = fract(time + start) - age;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    // Only the stretch just behind the front of the streak is drawn, and it fades out
    fragmentShader: `
      uniform vec3 colour;
      uniform float tail;
      varying float behind;
      void main() {
        if (behind < 0.0 || behind > tail) discard;
        gl_FragColor = vec4(colour, 0.8 * (1.0 - behind / tail));
        #include <colorspace_fragment>
      }`,
  })

/** The upright slice through the middle of the car, with smoke moving along it. */
export function AirflowSlice({ air }: { air: Airflow }) {
  const { left, right, bottom, top, columns, rows } = air.grid
  const material = useMemo(makeStreakMaterial, [])

  const { texture, streaks } = useMemo(() => {
    const texture = new DataTexture(paintSpeed(air), columns, rows)
    texture.colorSpace = SRGBColorSpace
    texture.magFilter = LinearFilter
    texture.minFilter = LinearFilter
    texture.needsUpdate = true
    const { position, age, start } = buildStreaks(air, 700)
    const streaks = new BufferGeometry()
    streaks.setAttribute('position', new BufferAttribute(position, 3))
    streaks.setAttribute('age', new BufferAttribute(age, 1))
    streaks.setAttribute('start', new BufferAttribute(start, 1))
    return { texture, streaks }
  }, [air, columns, rows])

  useEffect(() => () => material.dispose(), [material])
  useEffect(
    () => () => {
      texture.dispose()
      streaks.dispose()
    },
    [texture, streaks],
  )

  useFrame((_, seconds) => {
    if (!still()) material.uniforms.time.value = (material.uniforms.time.value + seconds / LOOP) % 1
  })

  return (
    <>
      <mesh position={[(left + right) / 2, (bottom + top) / 2, 0]}>
        <planeGeometry args={[right - left, top - bottom]} />
        {/* Pushed back a touch so the smoke, drawn in the same place, stays in front */}
        <meshBasicMaterial
          map={texture} side={DoubleSide} transparent alphaTest={0.5} toneMapped={false}
          polygonOffset polygonOffsetFactor={1} polygonOffsetUnits={1}
        />
      </mesh>
      <mesh geometry={streaks} material={material} renderOrder={1} />
    </>
  )
}
