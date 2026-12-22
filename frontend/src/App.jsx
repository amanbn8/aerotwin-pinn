import { useEffect, useMemo, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import Blade from './Blade'
import { bladeSettings, buildBlade } from './bladeGeometry'
import { stops, thetaAt, toKelvin } from './heat'
import './App.css'

export default function App() {
  const [wireframe, setWireframe] = useState(false)
  const [spin, setSpin] = useState(true)

  // temperatures from the PINN (made by backend/export_blade_temps.py)
  const [temps, setTemps] = useState(null)
  const [problem, setProblem] = useState('')
  const [showTemps, setShowTemps] = useState(true)
  const [time, setTime] = useState(1) // 0 = start of the run, 1 = end
  const [playing, setPlaying] = useState(false)
  const [pointed, setPointed] = useState(null) // vertex under the mouse

  // build the blade once, not on every render
  const geometry = useMemo(() => buildBlade(bladeSettings), [])
  const nVertices = geometry.attributes.position.count
  const nTriangles = geometry.index.count / 3

  useEffect(() => {
    fetch('blade_temps.json')
      .then((res) => res.json())
      .then((data) => {
        // the file has one number for each vertex, so the counts must match
        if (data.n_vertices === nVertices) {
          setTemps(data)
        } else {
          setProblem('blade_temps.json does not match this mesh. Run export_blade_temps.py again.')
        }
      })
      .catch(() => setProblem('blade_temps.json not found. Run backend/export_blade_temps.py first.'))
  }, [nVertices])

  // move the time forward while playing, the whole run takes about 6 seconds
  useEffect(() => {
    if (!playing) return
    const timer = setInterval(() => {
      setTime((t) => {
        if (t >= 1) {
          setPlaying(false)
          return 1
        }
        return Math.min(t + 0.01, 1)
      })
    }, 60)
    return () => clearInterval(timer)
  }, [playing])

  const theta = useMemo(() => (temps ? thetaAt(temps.theta, time) : null), [temps, time])

  let coldest = 0
  let hottest = 0
  let mean = 0
  let seconds = 0
  let lastSecond = 0
  if (theta) {
    coldest = Infinity
    hottest = -Infinity
    for (const v of theta) {
      coldest = Math.min(coldest, v)
      hottest = Math.max(hottest, v)
      mean += v / theta.length
    }
    lastSecond = temps.seconds[temps.seconds.length - 1]
    seconds = time * lastSecond
  }

  function play() {
    // at the end of the run, start again from the beginning
    if (time >= 1) setTime(0)
    setPlaying(true)
  }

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
        {!temps && <p className="note">{problem || 'Loading the temperatures...'}</p>}

        {temps && (
          <>
            <label>
              <input
                type="checkbox"
                checked={showTemps}
                onChange={(e) => setShowTemps(e.target.checked)}
              />
              Show temperature from the PINN
            </label>

            <div className="time-row">
              <span>Time</span>
              <span>
                {seconds.toFixed(1)} s of {lastSecond.toFixed(1)} s
              </span>
            </div>
            <input
              className="slider"
              type="range"
              min="0"
              max="1"
              step="0.005"
              value={time}
              aria-label="Time"
              onChange={(e) => {
                setPlaying(false)
                setTime(Number(e.target.value))
              }}
            />
            <button onClick={playing ? () => setPlaying(false) : play}>
              {playing ? 'Pause' : 'Play'}
            </button>

            <div
              className="colour-bar"
              style={{ background: `linear-gradient(to right, ${stops.join(', ')})` }}
            />
            <div className="colour-labels">
              <span>{toKelvin(0, temps)} K</span>
              <span>{toKelvin(0.5, temps)} K</span>
              <span>{toKelvin(1, temps)} K</span>
            </div>

            <table>
              <tbody>
                <tr>
                  <td>Coolest point</td>
                  <td>{toKelvin(coldest, temps).toFixed(0)} K</td>
                </tr>
                <tr>
                  <td>Mean (mesh points)</td>
                  <td>{toKelvin(mean, temps).toFixed(0)} K</td>
                </tr>
                <tr>
                  <td>Hottest point</td>
                  <td>{toKelvin(hottest, temps).toFixed(0)} K</td>
                </tr>
                <tr>
                  <td>Under the mouse</td>
                  <td>
                    {showTemps && pointed !== null
                      ? toKelvin(theta[pointed], temps).toFixed(0) + ' K'
                      : '-'}
                  </td>
                </tr>
              </tbody>
            </table>

            <p className="note">
              These are predictions from the network trained on the heat equation only, not
              measurements. The blade starts at {toKelvin(0, temps)} K and the gas is at{' '}
              {toKelvin(1, temps)} K. The first second or so is the least accurate part, see
              the notes.
            </p>
          </>
        )}

        <p className="hint">
          Drag to rotate, scroll to zoom, right click to pan. Point at the blade to read a
          temperature.
        </p>
      </aside>

      <main className="viewer">
        {/* flat = no tone mapping, so the colours on the blade match the colour bar */}
        <Canvas flat camera={{ position: [3.2, 1.3, 4], fov: 40 }}>
          <color attach="background" args={['#14181d']} />
          <ambientLight intensity={showTemps && theta ? 1.6 : 0.6} />
          <directionalLight position={[4, 5, 3]} intensity={showTemps && theta ? 1.2 : 2.2} />
          <directionalLight position={[-4, 2, -3]} intensity={0.8} />

          <Blade
            geometry={geometry}
            wireframe={wireframe}
            theta={showTemps ? theta : null}
            onPoint={setPointed}
          />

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
