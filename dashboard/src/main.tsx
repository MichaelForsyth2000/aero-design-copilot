import '@fontsource-variable/inter'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { CarView } from './CarView'
import { Dashboard } from './Dashboard'
import './style.css'
import { WingView } from './WingView'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Dashboard carView={CarView} wingView={WingView} />
  </StrictMode>,
)
