import { useMemo, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import Blade from './Blade'
import { bladeSettings, buildBlade } from './bladeGeometry'
import './App.css'

export default function App() {
  const [wireframe, setWireframe] = useState(false)
  const [spin, setSpin] = useState(true)

  // build the blade once, not on every render
  const geometry = useMemo(() => buildBlade(bladeSettings), [])
  const nVertices = geometry.attributes.position.count
  const nTriangles = geometry.index.count / 3

  return (
    <div className="app">
      <aside className="panel">
        <h1>AeroTwin</h1>
        <p className="subtitle">Turbine blade digital twin</p>

        <h2>Blade mesh</h2>
        <table>
          <tbody>
            <tr>
              <td>Slices along height</td>
              <td>{bladeSettings.nSpan}</td>
            </tr>
            <tr>
              <td>Vertices</td>
              <td>{nVertices}</td>
            </tr>
            <tr>
              <td>Triangles</td>
              <td>{nTriangles}</td>
            </tr>
            <tr>
              <td>Twist root to tip</td>
              <td>{bladeSettings.twistDeg}&deg;</td>
            </tr>
          </tbody>
        </table>

        <h2>View</h2>
        <label>
          <input
            type="checkbox"
            checked={wireframe}
            onChange={(e) => setWireframe(e.target.checked)}
          />
          Show mesh (wireframe)
        </label>
        <label>
          <input
            type="checkbox"
            checked={spin}
            onChange={(e) => setSpin(e.target.checked)}
          />
          Auto rotate
        </label>

        <h2>Temperature</h2>
        <p className="note">
          Not connected yet. The PINN predictions will be drawn on the blade as
          a heatmap in week 2.
        </p>

        <p className="hint">Drag to rotate, scroll to zoom, right click to pan.</p>
      </aside>

      <main className="viewer">
        <Canvas camera={{ position: [3.2, 1.3, 4], fov: 40 }}>
          <color attach="background" args={['#14181d']} />
          <ambientLight intensity={0.6} />
          <directionalLight position={[4, 5, 3]} intensity={2.2} />
          <directionalLight position={[-4, 2, -3]} intensity={0.8} />

          <Blade geometry={geometry} wireframe={wireframe} />

          <gridHelper
            args={[6, 12, '#3a444f', '#262d35']}
            position={[0, -bladeSettings.span / 2 - 0.24, 0]}
          />
          <OrbitControls autoRotate={spin} autoRotateSpeed={1.2} />
        </Canvas>
      </main>
    </div>
  )
}
