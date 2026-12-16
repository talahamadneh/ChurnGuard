import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import '@testing-library/jest-dom/vitest'

vi.mock('axios', () => ({
  default: {
    create: () => ({
      get: vi.fn((path) => {
        if (path === '/api/overview') {
          return Promise.resolve({
            data: {
              original_records: 3150,
              cleaned_records: 2850,
              training_records: 2279,
              approved_features: 10,
              evaluated_classifiers: 6,
              selected_model: 'Random Forest',
              validation_f1: 0.8494,
              validation_recall: 0.8792,
              validation_business_cost: 5740,
              validation_business_threshold: 0.215,
              class_distribution: { retained: 1923, churn: 356 },
              holdout_status: 'PENDING_INSTRUCTOR_APPROVAL',
            },
          })
        }
        return Promise.resolve({ data: [] })
      }),
      post: vi.fn(() => Promise.resolve({ data: { threshold: 0.215 } })),
    }),
  },
}))

globalThis.ResizeObserver = class ResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

import App from './App'

afterEach(cleanup)

describe('ChurnGuard frontend', () => {
  it('renders the overview and holdout status', async () => {
    window.history.pushState({}, '', '/')
    render(<App />)
    expect(await screen.findByText('Executive Overview')).toBeInTheDocument()
    expect(screen.getAllByText('Random Forest').length).toBeGreaterThan(0)
  })

  it('renders the robustness route without crashing on an array response', async () => {
    window.history.pushState({}, '', '/robustness')
    render(<App />)
    expect((await screen.findAllByText('Robustness & Explainability')).length).toBeGreaterThan(0)
  })
})
