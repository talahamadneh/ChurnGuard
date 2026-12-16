import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import '@testing-library/jest-dom/vitest'

const mockApi = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))

vi.mock('axios', () => ({
  default: { create: () => mockApi },
}))

vi.mock('recharts', async () => {
  const React = await import('react')
  const Stub = ({ children }) => React.createElement('div', null, children)
  return Object.fromEntries([
    'Bar', 'BarChart', 'CartesianGrid', 'Cell', 'ErrorBar', 'Legend', 'Line', 'LineChart',
    'Pie', 'PieChart', 'ReferenceLine', 'ResponsiveContainer', 'Tooltip', 'XAxis', 'YAxis',
  ].map((name) => [name, Stub]))
})

globalThis.ResizeObserver = class ResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

import App from './App'

const record = {
  call_failure: 2,
  subscription_length: 24,
  seconds_of_use: 5000,
  frequency_of_use: 60,
  frequency_of_sms: 20,
  distinct_called_numbers: 25,
  charge_amount: 2,
  age_group: 3,
  complains: 0,
  tariff_plan: 1,
}

const overview = {
  original_records: 3150,
  cleaned_records: 2850,
  training_records: 2279,
  approved_features: 10,
  evaluated_classifiers: 6,
  selected_model: 'Random Forest',
  class_distribution: { retained: 1923, churn: 356 },
  validation_default: { threshold: 0.5, f1: 0.8494, recall: 0.8792, total_cost: 9960 },
  validation_cost_sensitive: { threshold: 0.215, f1: 0.7711, recall: 0.9747, total_cost: 5740 },
  nested_validation_mean: { f1: 0.7704, recall: 0.9831, roc_auc: 0.9839, average_precision: 0.9161 },
  holdout_cost_comparison: { default_cost: 2060, selected_cost: 1580, reduction: 480, reduction_percent: 23.3, records: 571 },
  model_config: { model__n_estimators: 100, model__max_features: 0.7, model__class_weight: 'balanced' },
  frozen_threshold: 0.215,
}

const metrics = [
  { evaluation: 'full_holdout', threshold: 0.5, records: 571, accuracy: 0.9615, precision: 0.8617, recall: 0.9, f1: 0.8804, roc_auc: 0.9771, pr_auc: 0.915, tn: 468, fp: 13, fn: 9, tp: 81, total_cost: 2060 },
  { evaluation: 'full_holdout', threshold: 0.215, records: 571, accuracy: 0.9089, precision: 0.6397, recall: 0.9667, f1: 0.7699, roc_auc: 0.9771, pr_auc: 0.915, tn: 432, fp: 49, fn: 3, tp: 87, total_cost: 1580 },
  { evaluation: 'non_overlapping_holdout', threshold: 0.215, records: 568, accuracy: 0.9102, precision: 0.6391, recall: 0.9659, f1: 0.7692, roc_auc: 0.9789, pr_auc: 0.9286, tn: 432, fp: 48, fn: 3, tp: 85, total_cost: 1560 },
]

const fixtureRows = {
  '/api/overview': overview,
  '/api/model/comparison': [
    { model: 'Random Forest', variant: 'tuned', n_features: 10, f1: 0.8494, recall: 0.8792, roc_auc: 0.9824, average_precision: 0.9095, total_cost: 9960 },
  ],
  '/api/model/holdout': { metrics, authorization: { instructor_approval_claimed: false } },
  '/api/experiments/baseline': [{ model: 'Majority', variant: 'initial', scaled: false, n_features: 10, f1_mean: 0, auc_mean: 0.5 }],
  '/api/experiments/nested-validation': [{ outer_fold: 1, threshold: 0.215, inner_threshold: 0.215, f1: 0.74, recall: 0.97, roc_auc: 0.98, average_precision: 0.9, total_cost: 1320 }],
  '/api/experiments/robustness': [{ experiment: 'missing_values', level: 0.05, f1: 0.71, recall: 0.92, fp: 120, fn: 15, total_cost: 5400 }],
  '/api/experiments/robustness-runs': [0, 1, 2].flatMap((repetition) => [1, 2, 3, 4, 5].map((fold) => ({ experiment: 'missing_values', level: 0.05, repetition, fold, tn: 400, fp: 5, fn: 2, tp: 49, total_cost: 500 }))),
  '/api/experiments/calibration': [{ uncalibrated_brier: 0.0398, calibrated_brier: 0.0434 }],
  '/api/experiments/feature-importance': [{ feature: 'seconds_of_use', importance_mean: 0.23, importance_std: 0.06 }],
  '/api/experiments/error-analysis': [
    { subgroup: 'charge_amount', value: 1, rows: 450, accuracy: 0.96, precision: 0.68, recall: 1, f1: 0.81, fp: 15, fn: 0, positive_support: 32, negative_support: 418 },
    { subgroup: 'charge_amount', value: 5, rows: 26, accuracy: 1, precision: 0, recall: 0, f1: 0, fp: 0, fn: 0, positive_support: 0, negative_support: 26 },
  ],
  '/api/experiments/complexity': [
    { model: 'Decision Tree', parameter: 'model__max_depth', value: '1', train_or_validation: 'validation', f1: 0.54, accuracy: 0.89, roc_auc: 0.68 },
    { model: 'KNN', parameter: 'model__n_neighbors', value: '3', train_or_validation: 'validation', f1: 0.79, accuracy: 0.94, roc_auc: 0.95 },
    { model: 'Random Forest', parameter: 'model__n_estimators', value: '100', train_or_validation: 'validation', f1: 0.81, accuracy: 0.94, roc_auc: 0.98 },
  ],
  '/api/experiments/scaling': [{ model: 'KNN', variant: 'scaled', scaled: true, n_features: 10, f1_mean: 0.79, auc_mean: 0.95 }],
  '/api/experiments/feature-selection': [{ model: 'KNN', variant: 'eight', n_features: 8, f1_mean: 0.73, auc_mean: 0.94 }],
  '/api/experiments/tuning': Array.from({ length: 11 }, (_, index) => ({
    model: index < 6 ? 'Random Forest' : 'SVM',
    configuration: index + 1,
    params: JSON.stringify({ n_estimators: 100 + index }),
    mean_fit_f1: 0.85 - index * 0.01,
    std_fit_f1: 0.02,
    mean_fit_recall: 0.88 - index * 0.01,
    mean_fit_roc_auc: 0.98 - index * 0.01,
    mean_fit_average_precision: 0.91 - index * 0.01,
  })),
  '/api/experiments/knn-scratch': [
    { fold: 1, n: 456, scratch_accuracy: 0.94, sklearn_accuracy: 0.94, agreement_pct: 100, ties: 7 },
    { fold: 'pooled', n: 2279, scratch_accuracy: 0.939, sklearn_accuracy: 0.939, agreement_pct: 100, ties: 38 },
  ],
  '/api/experiments/learning-curves': [{ train_size: 1823, train_f1_mean: 0.968, validation_f1_mean: 0.847 }],
  '/api/experiments/threshold': [
    { threshold: 0.215, total_cost: 5740, precision: 0.64, recall: 0.97 },
    { threshold: 0.5, total_cost: 9840, precision: 0.8134715, recall: 0.8820225 },
  ],
  '/api/dataset/summary': {
    source: 'UCI Iranian Churn', original_records: 3150, cleaned_records: 2850, removed_duplicates: 300,
    training_records: 2279, held_out_records: 571, approved_features: Object.keys(record),
    class_distribution: { 0: 1923, 1: 356 }, split_method: 'StratifiedGroupKFold', random_state: 42,
    validation_folds: 5, original_group_overlap_count: 0, reduced_feature_overlap_records: 3,
  },
  '/api/dataset/features': Object.keys(record).map((name) => ({ name, description: name, data_type: 'Integer count', units: 'count', observed_range: '0–10' })),
  '/api/dataset/eda': {
    partition: 'training_only',
    quality: [{ feature: 'churn', count: 2279, missing: 0, unique: 2 }],
    descriptive: [{ feature: 'seconds_of_use', count: 2279, mean: 4555.58, min: 0, max: 17090 }],
    categories: [
      { feature: 'complains', code: 0, size: 2099, sum: 212, mean: 0.101 },
      { feature: 'complains', code: 1, size: 180, sum: 144, mean: 0.8 },
    ],
    correlations: [{ feature: 'seconds_of_use', churn: -0.298 }],
  },
  '/api/dataset/preview?page=1&size=10': { rows: [{ ...record, churn: 0 }], page: 1, size: 10, total: 2279, holdout_excluded: true },
}

function installApiFixtures() {
  mockApi.get.mockImplementation((path) => {
    const preview = path.match(/^\/api\/dataset\/preview\?page=(\d+)&size=(\d+)$/)
    if (preview) {
      return Promise.resolve({ data: { rows: [{ ...record, churn: 0 }], page: Number(preview[1]), size: Number(preview[2]), total: 2279, holdout_excluded: true } })
    }
    return Promise.resolve({ data: fixtureRows[path] ?? [] })
  })
  mockApi.post.mockImplementation((path, body) => {
    if (path === '/api/predict') {
      return Promise.resolve({ data: { predicted_class: 1, predicted_label: 'At Risk of Churn', risk_score: 0.4, score_type: 'uncalibrated_model_score', classification_threshold: 0.215, model_name: 'Random Forest' } })
    }
    if (body.threshold === 0.5) {
      return Promise.resolve({ data: { threshold: body.threshold, validation_only: true, precision: 0.8134715, recall: 0.8820225, f1: 0.8463612, fp: 72, fn: 42, total_cost: 9840, cost_per_customer: 4.32 } })
    }
    return Promise.resolve({ data: { threshold: body.threshold, validation_only: true, precision: 0.6379, recall: 0.9747, f1: 0.7711, fp: 197, fn: 9, total_cost: 5740, cost_per_customer: 2.52 } })
  })
}

function visit(path) {
  window.history.pushState({}, '', path)
  return render(<App />)
}

beforeEach(() => {
  vi.clearAllMocks()
  installApiFixtures()
})
afterEach(cleanup)

describe('ChurnGuard frontend evidence and interactions', () => {
  it('renders the training partition and keeps validation and holdout evidence separate', async () => {
    visit('/')
    expect(await screen.findByText('Training partition class balance')).toBeInTheDocument()
    expect(screen.getByText('Validation · classifier predict() · 0.500 reference')).toBeInTheDocument()
    expect(screen.getByText('Validation · score ≥ 0.215')).toBeInTheDocument()
    expect(screen.getByText(/Five scores equal exactly 0.500/)).toBeInTheDocument()
    expect(screen.getByText('Final holdout cost comparison')).toBeInTheDocument()
    expect(screen.getByText('2,060 → 1,580 NIS')).toBeInTheDocument()
    expect(screen.getByText(/nested group-aware validation/i)).toBeInTheDocument()
  })

  it('renders each approved prediction input once and submits exactly the ten-feature contract', async () => {
    const { container } = visit('/predict')
    await screen.findByRole('heading', { name: 'Customer profile' })
    const form = container.querySelector('form')
    const fields = [...form.querySelectorAll('input[name], select[name]')]
    const names = fields.map((field) => field.name)
    expect(names).toHaveLength(10)
    expect(new Set(names).size).toBe(10)
    expect([...names].sort()).toEqual(Object.keys(record).sort())

    const ageGroup = form.querySelector('#age_group')
    fireEvent.change(ageGroup, { target: { value: '0' } })
    fireEvent.invalid(ageGroup)
    expect(ageGroup.validationMessage).toBe('Enter a value of at least 1.')
    fireEvent.click(screen.getByRole('button', { name: 'Reset form' }))
    expect(ageGroup.value).toBe(String(record.age_group))
    expect(ageGroup.validity.valid).toBe(true)

    fireEvent.click(screen.getByRole('button', { name: 'Assess churn risk' }))
    await waitFor(() => expect(mockApi.post).toHaveBeenCalledWith('/api/predict', record))
    expect(mockApi.post).toHaveBeenCalledWith('/api/predict', record)
    expect(screen.getByText(/not a churn probability/i)).toBeInTheDocument()
    expect(screen.getByText('0.400')).toBeInTheDocument()
    expect(screen.queryByText('40.0%')).not.toBeInTheDocument()
  })

  it('labels robustness conditions, repetition counts, and subgroup sample sizes', async () => {
    visit('/robustness')
    expect(await screen.findByText('Missing values · 5% of cells')).toBeInTheDocument()
    expect(screen.getByText('Repetitions per fold')).toBeInTheDocument()
    expect(screen.getAllByText('3').length).toBeGreaterThan(0)
    fireEvent.click(screen.getByRole('tab', { name: 'Error analysis' }))
    expect(screen.getByText('Group value')).toBeInTheDocument()
    expect(screen.getByText('Sample size')).toBeInTheDocument()
  })

  it('simulates validation thresholds and resets to the frozen selected value', async () => {
    visit('/decision')
    const slider = screen.getByRole('slider')
    await screen.findByText('Reset to selected 0.215')
    fireEvent.change(slider, { target: { value: '0.500' } })
    await waitFor(() => expect(mockApi.post).toHaveBeenLastCalledWith(
      '/api/threshold/simulate',
      { threshold: 0.5 },
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    ))
    expect(await screen.findByText('0.846')).toBeInTheDocument()
    expect(screen.getByText('72')).toBeInTheDocument()
    expect(screen.getByText('42')).toBeInTheDocument()
    expect(screen.getByText('9,840 NIS')).toBeInTheDocument()
    expect(screen.getByText(/does not modify the selected model/i)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Reset to selected 0.215' }))
    await waitFor(() => expect(mockApi.post).toHaveBeenLastCalledWith(
      '/api/threshold/simulate',
      { threshold: 0.215 },
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    ))
  })

  it('renders experiment names, selected-feature configurations, and saved KNN verification', async () => {
    visit('/experiments')
    expect(await screen.findByText('Scaling experiment')).toBeInTheDocument()
    expect(screen.getByText('Feature-selection configurations')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('tab', { name: 'KNN from scratch' }))
    expect(await screen.findByRole('heading', { name: 'KNN from scratch' })).toBeInTheDocument()
    expect(screen.getAllByText('100.0%').length).toBeGreaterThan(0)
  })

  it('shows primary holdout separately from nested validation and overlap sensitivity', async () => {
    visit('/performance')
    expect(await screen.findByRole('tab', { name: 'Nested validation' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('tab', { name: 'Final holdout' }))
    expect(await screen.findByRole('heading', { name: 'Final holdout' })).toBeInTheDocument()
    expect(screen.getAllByText('Primary full holdout').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Supplementary non-overlap').length).toBeGreaterThan(0)
    expect(screen.getAllByText('468').length).toBeGreaterThan(0)
    expect(screen.getAllByText('1,580').length).toBeGreaterThan(0)
  })

  it('filters and paginates all saved hyperparameter configurations', async () => {
    visit('/experiments')
    fireEvent.click(await screen.findByRole('tab', { name: 'Hyperparameter tuning (11)' }))
    expect(await screen.findByText('11 matching saved configurations')).toBeInTheDocument()
    expect(screen.getByText('Page 1 / 2')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Next' }))
    expect(screen.getByText('Page 2 / 2')).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('Filter by model'), { target: { value: 'Random Forest' } })
    expect(await screen.findByText('6 matching saved configurations')).toBeInTheDocument()
    expect(screen.getByText('Page 1 / 1')).toBeInTheDocument()
  })

  it('shows training-only dataset evidence and supports preview page sizing', async () => {
    visit('/dataset')
    expect(await screen.findByRole('heading', { name: 'Dataset explorer' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('tab', { name: 'Exploratory analysis' }))
    expect(await screen.findByText('Saved categorical rates · training partition')).toBeInTheDocument()
    expect(screen.getByText('80.0%')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('tab', { name: 'Training preview' }))
    fireEvent.change(screen.getByLabelText('Rows per page'), { target: { value: '25' } })
    await waitFor(() => expect(mockApi.get).toHaveBeenCalledWith('/api/dataset/preview?page=1&size=25', expect.objectContaining({ signal: expect.any(AbortSignal) })))
    expect(await screen.findByText(/Target is visible for training examples only/)).toBeInTheDocument()
  })

  it('reports undefined subgroup recall when verified training support is zero', async () => {
    visit('/robustness')
    fireEvent.click(await screen.findByRole('tab', { name: 'Error analysis' }))
    fireEvent.change(screen.getByLabelText('Subgroup feature'), { target: { value: 'charge_amount' } })
    expect(await screen.findByText('Undefined · no churn support')).toBeInTheDocument()
    expect(screen.getAllByText('26').length).toBeGreaterThan(0)
  })
})
