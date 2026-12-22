import * as THREE from 'three'

// Colour scale for the temperature, dark purple (cold) to pale yellow (hot).
// The five colours are taken from matplotlib's inferno map, which the plots
// in docs/ use too. I left out the black end of it so a cold blade can still
// be seen on the dark background.
export const stops = ['#420a68', '#932667', '#dd513a', '#fca50a', '#fcffa4']

const stopRgb = stops.map((hex) => {
  const n = parseInt(hex.slice(1), 16)
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]
})

const colour = new THREE.Color()

// theta = 0 is the starting temperature, theta = 1 is the gas temperature
// writes r, g, b into the array at position i
export function writeColour(theta, array, i) {
  const x = Math.min(Math.max(theta, 0), 1) * (stopRgb.length - 1)
  const k = Math.min(Math.floor(x), stopRgb.length - 2)
  const f = x - k
  const a = stopRgb[k]
  const b = stopRgb[k + 1]
  // mix in sRGB like the css gradient in the legend does, then let three
  // convert it to the colour space it works in
  colour.setRGB(
    a[0] + (b[0] - a[0]) * f,
    a[1] + (b[1] - a[1]) * f,
    a[2] + (b[2] - a[2]) * f,
    THREE.SRGBColorSpace,
  )
  array[i] = colour.r
  array[i + 1] = colour.g
  array[i + 2] = colour.b
}

// theta at every vertex at a time between the saved frames
// time goes from 0 (start of the run) to 1 (end of the run)
export function thetaAt(frames, time) {
  const x = time * (frames.length - 1)
  const k = Math.min(Math.floor(x), frames.length - 2)
  const f = x - k
  const before = frames[k]
  const after = frames[k + 1]
  const out = new Float32Array(before.length)
  for (let i = 0; i < out.length; i++) {
    out[i] = before[i] + (after[i] - before[i]) * f
  }
  return out
}

export function toKelvin(theta, temps) {
  return temps.t_start_kelvin + (temps.t_gas_kelvin - temps.t_start_kelvin) * theta
}
