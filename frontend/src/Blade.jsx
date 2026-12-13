import { bladeSettings } from './bladeGeometry'

// the blade plus a simple platform block under it
export default function Blade({ geometry, wireframe }) {
  return (
    <group position={[0, -bladeSettings.span / 2, 0]}>
      <mesh geometry={geometry}>
        <meshStandardMaterial
          color="#aab4be"
          metalness={0.35}
          roughness={0.4}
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
