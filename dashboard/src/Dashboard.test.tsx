import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import { Dashboard } from './Dashboard'

afterEach(cleanup)

test('the address says whether to show the car or the wing', async () => {
  vi.stubGlobal('fetch', async () => new Response('', { status: 404 }))
  window.location.hash = '#wing'
  render(<Dashboard carView={() => null} wingView={() => null} />)
  expect(screen.getByRole('link', { name: 'Wing' }).getAttribute('aria-current')).toBe('page')
  window.location.hash = '#car'
  await waitFor(() =>
    expect(screen.getByRole('link', { name: 'Car' }).getAttribute('aria-current')).toBe('page'),
  )
  // The wing is kept, only hidden
  expect(document.querySelectorAll('.page[hidden]').length).toBe(1)
})
