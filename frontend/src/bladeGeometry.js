import * as THREE from 'three'

// blade shape settings, all lengths are relative to the root chord
export const bladeSettings = {
  span: 2.2, // height of the blade
  tipChord: 0.65, // tip chord / root chord
  twistDeg: 28, // how much the tip is turned compared to the root
  thickness: 0.16, // max thickness / chord
  camber: 0.09, // max camber / chord
  camberPos: 0.4, // where the max camber sits along the chord
  nOutline: 40, // points on each side of the aerofoil
  nSpan: 30, // number of slices along the height
}

// one aerofoil section with chord = 1 (NACA 4-digit formulas)
// points go round the outline: top side from the back to the front,
// then the bottom side back again
function aerofoilOutline(s) {
  const top = []
  const bottom = []
  const m = s.camber
  const p = s.camberPos

  for (let i = 0; i <= s.nOutline; i++) {
    // cosine spacing gives more points near the rounded front edge
    const x = 0.5 * (1 - Math.cos((Math.PI * i) / s.nOutline))

    const yt =
      5 *
      s.thickness *
      (0.2969 * Math.sqrt(x) -
        0.126 * x -
        0.3516 * x ** 2 +
        0.2843 * x ** 3 -
        0.1036 * x ** 4)

    let yc
    if (x < p) {
      yc = (m / p ** 2) * (2 * p * x - x * x)
    } else {
      yc = (m / (1 - p) ** 2) * (1 - 2 * p + 2 * p * x - x * x)
    }

    top.push([x, yc + yt])
    bottom.push([x, yc - yt])
  }

  // the two sides share the first and last point, so skip those on the bottom
  return [...top.reverse(), ...bottom.slice(1, -1)]
}

// stack the outline along the height, shrinking and twisting it on the way up
export function buildBlade(s = bladeSettings) {
  const outline = aerofoilOutline(s)
  const nRing = outline.length
  const positions = []
  const indices = []

  for (let k = 0; k <= s.nSpan; k++) {
    const f = k / s.nSpan
    const chord = 1 + (s.tipChord - 1) * f
    const angle = THREE.MathUtils.degToRad(s.twistDeg) * f
    const cos = Math.cos(angle)
    const sin = Math.sin(angle)

    for (const [x, y] of outline) {
      // twist about a point 40% along the chord
      const px = (x - 0.4) * chord
      const pz = y * chord
      positions.push(px * cos - pz * sin, s.span * f, px * sin + pz * cos)
    }
  }

  // side walls: two triangles for every small patch between two slices
  for (let k = 0; k < s.nSpan; k++) {
    for (let j = 0; j < nRing; j++) {
      const a = k * nRing + j
      const b = k * nRing + ((j + 1) % nRing)
      const c = a + nRing
      const d = b + nRing
      indices.push(a, c, d, a, d, b)
    }
  }

  // flat caps on the root and the tip so the blade is closed
  addCap(positions, indices, 0, nRing, false)
  addCap(positions, indices, s.nSpan * nRing, nRing, true)

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return geometry
}

// the cap gets its own copy of the ring points so its edge stays sharp
function addCap(positions, indices, ringStart, nRing, facingUp) {
  const first = positions.length / 3
  let cx = 0
  let cz = 0

  for (let j = 0; j < nRing; j++) {
    const i = (ringStart + j) * 3
    positions.push(positions[i], positions[i + 1], positions[i + 2])
    cx += positions[i]
    cz += positions[i + 2]
  }

  const centre = positions.length / 3
  positions.push(cx / nRing, positions[ringStart * 3 + 1], cz / nRing)

  for (let j = 0; j < nRing; j++) {
    const a = first + j
    const b = first + ((j + 1) % nRing)
    if (facingUp) {
      indices.push(centre, b, a)
    } else {
      indices.push(centre, a, b)
    }
  }
}
