import { useEffect, useState, type ComponentProps } from 'react'
import { App } from './App'
import type { Backend } from './backend'
import { WingPage } from './WingPage'

type Page = 'car' | 'wing'
const current = (): Page => (window.location.hash === '#wing' ? 'wing' : 'car')

type Props = {
  backend?: Backend
  carView: ComponentProps<typeof App>['view']
  wingView: ComponentProps<typeof WingPage>['view']
}

/** The page header, and either the car or the wing below it. */
export function Dashboard({ backend, carView, wingView }: Props) {
  const [page, setPage] = useState(current)
  const [wingOpened, setWingOpened] = useState(page === 'wing')
  useEffect(() => {
    const follow = () => {
      setPage(current())
      if (current() === 'wing') setWingOpened(true)
    }
    window.addEventListener('hashchange', follow)
    return () => window.removeEventListener('hashchange', follow)
  }, [])

  return (
    <>
      <header>
        <h1>Aero design copilot</h1>
        <nav aria-label="What to design">
          <a href="#car" aria-current={page === 'car' ? 'page' : undefined}>Car</a>
          <a href="#wing" aria-current={page === 'wing' ? 'page' : undefined}>Wing</a>
        </nav>
        <p>See a car's drag change as you reshape it, predicted by AI trained on 499 simulations</p>
        <a href="https://github.com/MichaelForsyth2000/aero-design-copilot">Code on GitHub</a>
      </header>
      {/* Hidden rather than removed, so a design or a chat is still there on the way back */}
      <div className="page" hidden={page !== 'car'}><App view={carView} backend={backend} /></div>
      {wingOpened && <div className="page" hidden={page !== 'wing'}><WingPage view={wingView} /></div>}
    </>
  )
}
