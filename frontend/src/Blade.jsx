import { useEffect } from 'react'
import * as THREE from 'three'
import { bladeSettings } from './bladeGeometry'
import { writeColour, writeDiffColour } from './heat'

// the blade plus a simple platform block under it
// theta is one number for each vertex, or null to draw the plain grey blade
// with isDifference the numbers are network minus grid and get the blue to
// red colours instead of the temperature ones
export default function Blade({ geometry, wireframe, theta, isDifference, onPoint }) {
  // give every vertex its colour whenever the numbers change
  useEffect(() => {
    if (!theta) return
    const write = isDifference ? writeDiffColour : writeColour
    const colours = new Float32Array(theta.length * 3)
    for (let i = 0; i < theta.length; i++) {
      write(theta[i], colours, i * 3)
    }
    geometry.setAttribute('color', new THREE.BufferAttribute(colours, 3))
  }, [geometry, theta, isDifference])

  // find which corner of the triangle under the mouse is the closest one
  function handleMove(e) {
    if (!theta) return
    const position = geometry.attributes.position
    const point = e.object.worldToLocal(e.point.clone())
    const corner = new THREE.Vector3()
    let best = e.face.a
    let bestDistance = Infinity
    for (const i of [e.face.a, e.face.b, e.face.c]) {
      const d = corner.fromBufferAttribute(position, i).distanceTo(point)
      if (d < bestDistance) {
        best = i
        bestDistance = d
      }
    }
    onPoint(best)
  }

  return (
    <group position={[0, -bladeSettings.span / 2, 0]}>
      <mesh geometry={geometry} onPointerMove={handleMove} onPointerOut={() => onPoint(null)}>
        {/* the key makes react build a new material when the colours are switched on or off */}
        <meshStandardMaterial
          key={theta ? 'heat' : 'plain'}
          color={theta ? '#ffffff' : '#aab4be'}
          vertexColors={theta !== null}
          metalness={theta ? 0 : 0.35}
          roughness={theta ? 0.8 : 0.4}
          wireframe={wireframe}
        />
      </mesh>

      <mesh position={[0.05, -0.12, 0.05]}>
        <boxGeometry args={[1.4, 0.24, 0.7]} />
        <meshStandardMaterial
          color="#6b7480"
          metalness={0.35}
          roughness={0.55}
          wireframe={wireframe}
        />
      </mesh>
    </group>
  )
}
