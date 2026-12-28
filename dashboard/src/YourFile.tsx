import { useRef } from 'react'
import { saveLink, type Placing, type Sizes, type Upload } from './api'

type Props = {
  sizes: Sizes
  name?: string
  upload?: Upload
  loading: boolean
  problem?: string
  onChoose: (file: File) => void
  onPlace: (placing: Placing) => void
  onRemove: () => void
}

export function YourFile({ sizes, name, upload, loading, problem, onChoose, onPlace, onRemove }: Props) {
  const input = useRef<HTMLInputElement>(null)
  return (
    <div className="your-file">
      <h2>Files</h2>
      <input
        ref={input}
        type="file"
        accept=".stl,.step,.stp"
        aria-label="STL or STEP file"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0]
          if (file) onChoose(file)
          event.target.value = '' // so the same file can be chosen again after a change
        }}
      />
      <button type="button" disabled={loading} onClick={() => input.current?.click()}>
        Open STL or STEP file
      </button>
      <div aria-live="polite">
        {loading && <p>Reading {name}</p>}
        {upload?.sizes && (
          <p>
            {name} matches a car body the model knows, to within {Math.max(upload.gap, 0.1).toFixed(1)} mm.
            The sliders now show it.
          </p>
        )}
        {upload?.guess && <p>Showing {name}. The nose should face the arrow.</p>}
        {upload?.shrunk && <p>It was resized to 1 m, close to the size of the simulated cars.</p>}
      </div>
      {upload?.guess && (
        <div className="placing">
          <button
            type="button"
            disabled={loading}
            onClick={() => onPlace({ up: upload.up, turns: (upload.turns + 1) % 4 })}
          >
            Turn
          </button>
          <button
            type="button"
            disabled={loading}
            onClick={() => onPlace({ up: (upload.up + 1) % 6, turns: upload.turns })}
          >
            Tip over
          </button>
          <button type="button" onClick={onRemove}>Remove</button>
        </div>
      )}
      {!upload?.guess && (
        <p className="save">
          Save this shape as
          <a href={saveLink(sizes, 'stl')} download>STL</a>
          <a href={saveLink(sizes, 'step')} download>STEP</a>
        </p>
      )}
      {problem && <p role="alert">This file could not be used: {problem}.</p>}
    </div>
  )
}
