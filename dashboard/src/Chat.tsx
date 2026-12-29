import { useEffect, useRef, useState } from 'react'
import { sendMessage, type ChatReply, type Sizes, type Step } from './api'

const EXAMPLES = [
  'Cut the drag but keep the length',
  'How far can I trust this prediction?',
  'Which simulated car has the least drag?',
]

const DONE: Record<Step['tool'], string> = {
  predict_car: 'predicted a design',
  find_lower_drag: 'searched for lower drag',
  find_simulated_cars: 'looked up simulated cars',
  look_up_results: 'looked up my results',
  show_car: 'put a design on the screen',
}

const list = (steps: Step[]) =>
  [...new Set(steps.filter((step) => step.worked).map((step) => DONE[step.tool]))].join(', ')

type Turn = { question: string; reply?: ChatReply }
type Props = { sizes: Sizes; onShow: (sizes: Sizes) => void }

export function Chat({ sizes, onShow }: Props) {
  const [turns, setTurns] = useState<Turn[]>([])
  const [draft, setDraft] = useState('')
  const [waiting, setWaiting] = useState(false)
  const [problem, setProblem] = useState<string>()
  const latest = useRef(sizes)
  const log = useRef<HTMLDivElement>(null)

  useEffect(() => {
    latest.current = sizes
  }, [sizes])
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight
  }, [turns, problem])

  const send = async (text: string) => {
    const question = text.trim()
    if (!question || waiting) return
    const earlier = turns
    setTurns([...earlier, { question }])
    setDraft('')
    setProblem(undefined)
    setWaiting(true)
    try {
      const reply = await sendMessage(question, sizes, earlier.at(-1)?.reply?.chat)
      setTurns([...earlier, { question, reply }])
      // Leave the sliders alone if they were moved in the meantime
      if (reply.sizes && latest.current === sizes) onShow(reply.sizes)
    } catch (error) {
      setTurns(earlier)
      setDraft(question)
      setProblem(error instanceof Error ? error.message : String(error))
    }
    setWaiting(false)
  }

  return (
    <section className="chat" aria-label="Copilot">
      {(turns.length > 0 || problem) && (
        <div className="log" ref={log} aria-live="polite">
          {turns.map(({ question, reply }, index) => (
            <article key={index}>
              <p className="question">{question}</p>
              {reply ? (
                <>
                  <p className="answer">{reply.text}</p>
                  {reply.unsupported.length > 0 && (
                    <p className="warning">
                      Do not rely on {reply.unsupported.join(', ')}. No tool returned{' '}
                      {reply.unsupported.length === 1 ? 'that number' : 'those numbers'}.
                    </p>
                  )}
                  <p className="steps">
                    {list(reply.steps) ? `Copilot ${list(reply.steps)}` : 'Answered without a tool'}
                    {reply.sizes && (
                      <button type="button" onClick={() => onShow(reply.sizes!)}>
                        Show this design
                      </button>
                    )}
                  </p>
                </>
              ) : (
                <p className="steps">Working on it</p>
              )}
            </article>
          ))}
          {problem && <p role="alert">The copilot could not answer: {problem}.</p>}
        </div>
      )}
      {turns.length === 0 && !problem && (
        <div className="examples">
          {EXAMPLES.map((example) => (
            <button type="button" key={example} onClick={() => send(example)}>
              {example}
            </button>
          ))}
        </div>
      )}
      <form
        onSubmit={(event) => {
          event.preventDefault()
          send(draft)
        }}
      >
        <input
          type="text"
          aria-label="Ask the copilot"
          placeholder="Ask the copilot to change or explain this design"
          maxLength={2000}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
        />
        <button type="submit" className="main" disabled={waiting || !draft.trim()}>
          Send
        </button>
      </form>
    </section>
  )
}
