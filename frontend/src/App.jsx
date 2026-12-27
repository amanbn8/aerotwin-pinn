import { useEffect, useMemo, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import Blade from './Blade'
import { bladeSettings, buildBlade } from './bladeGeometry'
import { DIFF_RANGE, diffStops, stops, thetaAt, toKelvin } from './heat'
import './App.css'

// what the colours on the blade can show
const views = [
  { id: 'network', label: 'Network (PINN)' },
  { id: 'grid', label: 'Grid solution' },
  { id: 'difference', label: 'Difference (network - grid)' },
]

export default function App() {
  const [wireframe, setWireframe] = useState(false)
  const [spin, setSpin] = useState(true)

  // temperatures from the PINN (made by backend/export_blade_temps.py)
  const [temps, setTemps] = useState(null)
  const [problem, setProblem] = useState('')
  // the grid answer and the difference (made by backend/export_blade_reference.py)
  const [reference, setReference] = useState(null)
  const [view, setView] = useState('network')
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

  // the viewer still works without this second file, only the network view is left then
  useEffect(() => {
    fetch('blade_reference.json')
      .then((res) => res.json())
      .then((data) => {
        if (data.n_vertices === nVertices) setReference(data)
      })
      .catch(() => {})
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

  // the grid and difference views need the second file with the same number of frames
  const hasReference = temps && reference && reference.theta.length === temps.theta.length
  const shownView = hasReference ? view : 'network'
  const isDifference = shownView === 'difference'

  const theta = useMemo(() => {
    if (!temps) return null
    let frames = temps.theta
    if (shownView === 'grid') frames = reference.theta
    if (shownView === 'difference') frames = reference.difference
    return thetaAt(frames, time)
  }, [temps, reference, shownView, time])

  let coldest = 0
  let hottest = 0
  let mean = 0
  let seconds = 0
  let lastSecond = 0
  let kelvinPerTheta = 0
  if (theta) {
    coldest = Infinity
    hottest = -Infinity
    for (const v of theta) {
      coldest = Math.min(coldest, v)
      hottest = Math.max(hottest, v)
      // for the difference the mean is of the size, or too hot and too cold cancel
      mean += (isDifference ? Math.abs(v) : v) / theta.length
    }
    lastSecond = temps.seconds[temps.seconds.length - 1]
    seconds = time * lastSecond
    kelvinPerTheta = temps.t_gas_kelvin - temps.t_start_kelvin
  }

  // a difference in kelvin with its sign, like +12 K
  function signed(difference) {
    const k = Math.round(difference * kelvinPerTheta)
    return (k > 0 ? '+' : '') + k + ' K'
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
              Colour the blade
            </label>

            {views.map((v) => (
              <label key={v.id} className="choice">
                <input
                  type="radio"
                  name="view"
                  checked={shownView === v.id}
                  disabled={!hasReference && v.id !== 'network'}
                  onChange={() => setView(v.id)}
                />
                {v.label}
              </label>
            ))}
            {!hasReference && (
              <p className="note">
                For the other two run backend/export_blade_reference.py.
              </p>
            )}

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
              style={{
                background: `linear-gradient(to right, ${(isDifference ? diffStops : stops).join(', ')})`,
              }}
            />
            {isDifference ? (
              <div className="colour-labels">
                <span>{signed(-DIFF_RANGE)}</span>
                <span>0</span>
                <span>{signed(DIFF_RANGE)}</span>
              </div>
            ) : (
              <div className="colour-labels">
                <span>{toKelvin(0, temps)} K</span>
                <span>{toKelvin(0.5, temps)} K</span>
                <span>{toKelvin(1, temps)} K</span>
              </div>
            )}

            {isDifference ? (
              <table>
                <tbody>
                  <tr>
                    <td>Most too cold</td>
                    <td>{signed(coldest)}</td>
                  </tr>
                  <tr>
                    <td>Mean size (mesh points)</td>
                    <td>{Math.round(mean * kelvinPerTheta)} K</td>
                  </tr>
                  <tr>
                    <td>Most too hot</td>
                    <td>{signed(hottest)}</td>
                  </tr>
                  <tr>
                    <td>Under the mouse</td>
                    <td>{showTemps && pointed !== null ? signed(theta[pointed]) : '-'}</td>
                  </tr>
                </tbody>
              </table>
            ) : (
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
            )}

            {shownView === 'network' && (
              <p className="note">
                These are predictions from the network trained on the heat equation only, not
                measurements. The blade starts at {toKelvin(0, temps)} K and the gas is at{' '}
                {toKelvin(1, temps)} K. The first second or so is the least accurate part, see
                the notes.
              </p>
            )}
            {shownView === 'grid' && (
              <p className="note">
                The same blade solved without a network, by cutting it into {reference.cubes}{' '}
                small cubes and stepping the heat forward in time. Each mesh point shows the
                cube closest to it, which sits just under the skin.
              </p>
            )}
            {isDifference && (
              <p className="note">
                Network minus grid, both taken at the same cubes. Blue is where the network is
                too cold, red where it is too hot, grey where they agree. The colours stop at{' '}
                {Math.round(DIFF_RANGE * kelvinPerTheta)} K either way.
              </p>
            )}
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
            isDifference={isDifference}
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
