import '@fontsource-variable/inter'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { CarView } from './CarView'
import { Dashboard } from './Dashboard'
import './style.css'
import { WingView } from './WingView'

// "npm run build:public" makes the version with no server behind it. Other builds leave that code out
const backend = import.meta.env.MODE === 'public' ? await import('./browser/backend') : undefined

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Dashboard backend={backend} carView={CarView} wingView={WingView} />
  </StrictMode>,
)
