// The "smooth curve" (a Gaussian process) that predicts drag and lift, rebuilt from its settings.
// Python chose the settings. Only the last step of the fit happens here, which takes a moment.

export type CurveSettings = {
  middle: number[]
  spread: number[]
  length_scales: number[]
  size: number
  noise: number
  extra: number
  target_middle: number
  target_spread: number
  stretch: number
}

export class Curve {
  private readonly count: number
  private readonly points: Float64Array // every training car, scaled
  private readonly half: Float64Array // lower triangle: half times its mirror image is the kernel
  private readonly weights: Float64Array
  private readonly near: Float64Array

  constructor(private readonly settings: CurveSettings, training: number[][], targets: number[]) {
    const n = (this.count = training.length)
    this.points = new Float64Array(training.flatMap((row) => this.scale(row)))
    this.near = new Float64Array(n)
    const half = (this.half = new Float64Array(n * n))
    const { size, noise, extra, target_middle, target_spread } = settings
    const width = settings.middle.length
    for (let i = 0; i < n; i++) {
      this.compare(this.points.subarray(i * width, (i + 1) * width))
      half.set(this.near.subarray(0, i + 1), i * n)
      half[i * n + i] = size + noise + extra
    }
    // Cholesky factorisation, one row at a time
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let left = half[i * n + j]
        for (let k = 0; k < j; k++) left -= half[i * n + k] * half[j * n + k]
        half[i * n + j] = i === j ? Math.sqrt(left) : left / half[j * n + j]
      }
    }
    const weights = this.solve(new Float64Array(targets.map((y) => (y - target_middle) / target_spread)))
    for (let i = n - 1; i >= 0; i--) {
      let left = weights[i]
      for (let k = i + 1; k < n; k++) left -= half[k * n + i] * weights[k]
      weights[i] = left / half[i * n + i]
    }
    this.weights = weights
  }

  /** Subtract the average and divide by the spread, then by how quickly this measurement matters. */
  private scale(row: ArrayLike<number>) {
    const { middle, spread, length_scales } = this.settings
    return middle.map((mean, i) => (row[i] - mean) / spread[i] / length_scales[i])
  }

  /** Fill `near` with how alike this point is to every training car (a Matern 5/2 kernel). */
  private compare(point: ArrayLike<number>) {
    const { points, near } = this
    const width = point.length
    for (let i = 0; i < near.length; i++) {
      let squared = 0
      for (let c = 0; c < width; c++) squared += (points[i * width + c] - point[c]) ** 2
      const far = Math.sqrt(5 * squared)
      near[i] = this.settings.size * (1 + far + (far * far) / 3) * Math.exp(-far)
    }
  }

  /** Solve half times answer = right, in place. */
  private solve(right: Float64Array) {
    const { half, count: n } = this
    for (let i = 0; i < n; i++) {
      let left = right[i]
      const row = i * n
      for (let k = 0; k < i; k++) left -= half[row + k] * right[k]
      right[i] = left / half[row + i]
    }
    return right
  }

  private guess(measurements: ArrayLike<number>) {
    this.compare(this.scale(measurements))
    let guess = 0
    for (let i = 0; i < this.count; i++) guess += this.near[i] * this.weights[i]
    return guess * this.settings.target_spread + this.settings.target_middle
  }

  /** Half the width of the range. Only right straight after `guess`, whose sums it reuses. */
  private reach() {
    const { size, noise, target_spread, stretch } = this.settings
    let unsure = size + noise
    for (const part of this.solve(this.near)) unsure -= part * part
    return stretch * Math.sqrt(Math.max(unsure, 0)) * target_spread
  }

  /** The prediction, then the low and high end of its range. */
  predict(measurements: ArrayLike<number>): [number, number, number] {
    const middle = this.guess(measurements)
    const reach = this.reach()
    return [middle, middle - reach, middle + reach]
  }

  /** The high end only. The range is the slow part, so skip it if the middle is already above `beat`. */
  highEnd(measurements: ArrayLike<number>, beat: number) {
    const middle = this.guess(measurements)
    return middle > beat ? Infinity : middle + this.reach()
  }
}
