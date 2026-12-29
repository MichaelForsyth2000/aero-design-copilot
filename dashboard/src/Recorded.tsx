import { useState } from 'react'
import type { Recorded } from './api'

/** The public page has no copilot, because every answer costs money. It shows some real ones. */
export function RecordedChat({ answers }: { answers: Recorded[] }) {
  const [open, setOpen] = useState<number>()
  return (
    <section className="chat" aria-label="Recorded copilot answers">
      <h2>What the copilot says</h2>
      <p>
        On my own computer, Claude answers questions about a design and can change it. These are
        recorded answers from its tests, about the car this page opens with.
      </p>
      <div className="examples">
        {answers.map(({ question }, i) => (
          <button
            type="button"
            key={question}
            aria-expanded={open === i}
            onClick={() => setOpen(open === i ? undefined : i)}
          >
            {question}
          </button>
        ))}
      </div>
      {open !== undefined && <p className="answer" key={open}>{answers[open].answer}</p>}
    </section>
  )
}
