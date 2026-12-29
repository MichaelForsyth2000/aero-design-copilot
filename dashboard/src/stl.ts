/** A binary STL file of some triangles. scale turns their units into mm. */
export function toStl(vertices: ArrayLike<number>, triangles: ArrayLike<number>, scale = 1): Blob {
  const count = triangles.length / 3
  const file = new DataView(new ArrayBuffer(84 + 50 * count))
  let used = 0
  for (let t = 0; t < count; t++) {
    const [a, b, c] = [0, 1, 2].map((corner) =>
      [0, 1, 2].map((axis) => vertices[triangles[3 * t + corner] * 3 + axis] * scale),
    )
    const u = b.map((value, i) => value - a[i])
    const v = c.map((value, i) => value - a[i])
    const across = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    const size = Math.hypot(...across)
    if (size < 1e-6) continue // three points in a line, such as where the wing tip closes
    const start = 84 + 50 * used++
    const numbers = [...across.map((value) => value / size), ...a, ...b, ...c]
    numbers.forEach((value, i) => file.setFloat32(start + 4 * i, value, true))
  }
  file.setUint32(80, used, true)
  return new Blob([file.buffer.slice(0, 84 + 50 * used)], { type: 'model/stl' })
}

export function download(file: Blob, name: string) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(file)
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000)
}
