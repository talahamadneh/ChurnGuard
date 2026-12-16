import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { BrowserRouter, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import axios from 'axios'
import {
  Activity, AlertTriangle, BarChart3, CheckCircle2, ChevronLeft, ChevronRight,
  CircleHelp, Database, FlaskConical, Gauge, LayoutDashboard, Menu, ShieldCheck,
  Target, Users, X,
} from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, Cell, ErrorBar, Legend, Line, LineChart, Pie, PieChart,
  ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import './App.css'

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:5000'
const api = axios.create({ baseURL: API_BASE_URL, timeout: 10000 })

const SELECTED_THRESHOLD = 0.215
const DEFAULT_THRESHOLD = 0.5
const CHART_COLORS = { navy: '#0F172A', teal: '#0F766E', tealLight: '#5BB9AA', orange: '#EA8252', gray: '#94A3B8' }
const nav = [
  ['Overview', '/', LayoutDashboard],
  ['Customer Prediction', '/predict', Target],
  ['Model Performance', '/performance', Gauge],
  ['Experiments Lab', '/experiments', FlaskConical],
  ['Decision & Cost', '/decision', BarChart3],
  ['Robustness & Explainability', '/robustness', ShieldCheck],
  ['Dataset Explorer', '/dataset', Database],
  ['About & Methodology', '/about', CircleHelp],
]

const predictionFields = {
  age_group: { label: 'Age group', description: 'Age band code, not exact age.', min: 1, max: 5, section: 'profile' },
  charge_amount: { label: 'Charge amount band', description: 'Dataset charge band; not a currency amount.', min: 0, max: 10, section: 'profile' },
  complains: { label: 'Complaint status', description: 'Whether a complaint is recorded.', options: [[0, 'No complaint'], [1, 'Complaint']], section: 'profile' },
  tariff_plan: { label: 'Tariff plan', description: 'Customer tariff category.', options: [[1, 'Pay-as-you-go'], [2, 'Contract']], section: 'profile' },
  call_failure: { label: 'Call failures', description: 'Number of failed calls.', min: 0, max: 36, section: 'usage' },
  subscription_length: { label: 'Subscription length', description: 'Tenure in months.', min: 3, max: 47, section: 'usage', unit: 'months' },
  seconds_of_use: { label: 'Seconds of use', description: 'Total call usage.', min: 0, max: 17090, section: 'usage', unit: 'seconds' },
  frequency_of_use: { label: 'Frequency of use', description: 'Number of calls.', min: 0, max: 255, section: 'usage', unit: 'calls' },
  frequency_of_sms: { label: 'Frequency of SMS', description: 'Number of SMS messages.', min: 0, max: 522, section: 'usage', unit: 'messages' },
  distinct_called_numbers: { label: 'Distinct called numbers', description: 'Count of unique numbers called.', min: 0, max: 97, section: 'usage' },
}
const PREDICTION_FIELDS = Object.keys(predictionFields)
const profileFields = ['age_group', 'charge_amount', 'complains', 'tariff_plan']
const usageFields = ['call_failure', 'subscription_length', 'seconds_of_use', 'frequency_of_use', 'frequency_of_sms', 'distinct_called_numbers']
const defaults = {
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
const examples = [
  {
    name: 'Lower-use synthetic profile',
    values: { ...defaults, call_failure: 5, subscription_length: 8, seconds_of_use: 1800, frequency_of_use: 24, frequency_of_sms: 5, distinct_called_numbers: 10, charge_amount: 1, age_group: 2, complains: 1 },
  },
  {
    name: 'Higher-use synthetic profile',
    values: { ...defaults, call_failure: 1, subscription_length: 42, seconds_of_use: 12000, frequency_of_use: 180, frequency_of_sms: 90, distinct_called_numbers: 62, charge_amount: 7, age_group: 4, complains: 0, tariff_plan: 2 },
  },
]

const columnNames = {
  accuracy: 'Accuracy',
  age_group: 'Age group',
  average_precision: 'Average precision',
  average_precision_mean: 'Average precision',
  pr_auc: 'PR-AUC (Average Precision)',
  calibrated_brier: 'Calibrated Brier score',
  calibration: 'Calibration',
  charge_amount: 'Charge amount band',
  complains: 'Complaint status',
  cost_per_customer: 'Cost per customer (NIS)',
  cost_per_evaluation: 'Cost per evaluated prediction (NIS)',
  experiment: 'Experiment',
  f1: 'F1',
  f1_mean: 'Mean F1',
  fn: 'False negatives',
  fold_count: 'Validation folds',
  run_count: 'Saved runs',
  frequency_of_sms: 'SMS frequency',
  frequency_of_use: 'Call frequency',
  fp: 'False positives',
  importance_mean: 'Mean importance',
  importance_std: 'Importance SD',
  level: 'Level',
  mean_fit_f1: 'Mean tuning F1',
  model: 'Model',
  n_features: 'Feature count',
  parameter: 'Parameter',
  precision: 'Precision',
  recall: 'Recall',
  records: 'Records',
  evaluated_records: 'Predictions scored',
  negative_support: 'Non-churn support',
  positive_support: 'Churn support',
  removed_duplicates: 'Exact duplicates removed',
  repetition: 'Perturbation repetition',
  perturbation_repetitions: 'Repetitions per fold',
  roc_auc: 'ROC-AUC',
  rows: 'Sample size',
  scaled: 'Scaling',
  specificity: 'Specificity',
  subgroup: 'Subgroup',
  tariff_plan: 'Tariff plan',
  threshold: 'Threshold',
  total_cost: 'Total hypothetical cost (NIS)',
  train_f1_mean: 'Training F1',
  train_or_validation: 'Partition',
  train_size: 'Training rows',
  unit: 'Unit',
  data_type: 'Data type',
  observed_range: 'Observed training range',
  uncalibrated_brier: 'Uncalibrated Brier score',
  validation_f1_mean: 'Validation F1',
  value: 'Group value',
  variant: 'Configuration',
}

function formatNumber(value, digits = 3) {
  if (value === null || value === undefined || value === '') return '—'
  if (typeof value !== 'number') return String(value)
  return Number.isInteger(value) ? value.toLocaleString() : value.toFixed(digits)
}

function formatColumn(key) {
  return columnNames[key] || key.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function useApi(path) {
  const [response, setResponse] = useState({ path: null, data: null, error: '' })
  useEffect(() => {
    let active = true
    const controller = new AbortController()
    api.get(path, { signal: controller.signal })
      .then((result) => {
        if (active) setResponse({ path, data: result.data, error: '' })
      })
      .catch((error) => {
        if (active && !controller.signal.aborted) {
          setResponse({ path, data: null, error: error.response?.data?.detail || error.message })
        }
      })
    return () => {
      active = false
      controller.abort()
    }
  }, [path])
  const current = response.path === path
  return { data: current ? response.data : null, loading: !current, error: current ? response.error : '' }
}

function Layout({ children }) {
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()
  const current = nav.find((item) => item[1] === location.pathname)?.[0] || 'ChurnGuard'
  return (
    <div className="app-shell">
      {mobileOpen && <button className="sidebar-backdrop" aria-label="Close navigation" onClick={() => setMobileOpen(false)} />}
      <aside className={`sidebar ${collapsed ? 'collapsed' : ''} ${mobileOpen ? 'mobile-open' : ''}`} aria-label="Main navigation">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">CG</div>
          {!collapsed && <div><strong>ChurnGuard</strong><span>Predict. Understand. Retain.</span></div>}
        </div>
        <button className="collapse" onClick={() => setCollapsed((value) => !value)} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-expanded={!collapsed}>
          {collapsed ? <ChevronRight size={18} /> : <ChevronLeft size={18} />}
        </button>
        <nav>
          {nav.map(([label, path, Icon]) => (
            <NavLink key={path} to={path} onClick={() => setMobileOpen(false)}
              className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`} title={collapsed ? label : undefined}>
              <Icon size={19} aria-hidden="true" /><span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <button className="mobile-close" onClick={() => setMobileOpen(false)} aria-label="Close menu"><X /></button>
      </aside>
      <div className={`main-shell ${collapsed ? 'sidebar-collapsed' : ''}`}>
        <header className="topbar">
          <button className="menu-button" onClick={() => setMobileOpen(true)} aria-label="Open menu" aria-expanded={mobileOpen}><Menu /></button>
          <div><div className="breadcrumb">Analytics / {current}</div><h1>{current}</h1></div>
          <div className="status"><span aria-hidden="true" />Frozen model · threshold 0.215</div>
        </header>
        <main>{children}</main>
        <footer>
          <span>ChurnGuard · Academic decision-support prototype</span>
          <span>Student-authorized holdout · no instructor approval claimed</span>
        </footer>
      </div>
    </div>
  )
}

function PageHeader({ title, description, eyebrow }) {
  return <div className="page-header">
    {eyebrow && <span className="eyebrow">{eyebrow}</span>}
    <h2>{title}</h2><p>{description}</p>
  </div>
}

function MetricCard({ label, value, detail, tone = '', icon: Icon }) {
  return <article className={`metric-card ${tone}`}>
    {Icon && <span className="metric-icon"><Icon size={18} aria-hidden="true" /></span>}
    <div className="metric-label">{label}</div>
    <div className="metric-value">{value ?? '—'}</div>
    {detail && <div className="metric-detail">{detail}</div>}
  </article>
}

function ChartCard({ title, children, wide = false, height = 300, description, className = '' }) {
  return <article className={`card chart-card ${wide ? 'wide' : ''} ${className}`}>
    <div className="card-heading"><h3>{title}</h3>{description && <p>{description}</p>}</div>
    <div className="chart-wrap" style={{ height }}>{children}</div>
  </article>
}

function TableCard({ title, children, wide = false, description, className = '' }) {
  return <article className={`card table-card ${wide ? 'wide' : ''} ${className}`}>
    <div className="card-heading"><h3>{title}</h3>{description && <p>{description}</p>}</div>
    <div className="table-content">{children}</div>
  </article>
}

function DataTable({ rows, columns, emptyMessage = 'No saved evidence is available.', rowKey }) {
  if (!Array.isArray(rows) || rows.length === 0) return <div className="empty-state compact">{emptyMessage}</div>
  return <div className="table-scroll" role="region" aria-label="Scrollable result table" tabIndex={0}>
    <table className="data-table">
      <thead><tr>{columns.map((column) => <th key={column.id || column.key} scope="col">{column.label || formatColumn(column.key)}</th>)}</tr></thead>
      <tbody>{rows.map((row, index) => <tr key={rowKey ? rowKey(row, index) : index}>
        {columns.map((column) => {
          const value = row[column.accessor || column.key]
          const rendered = column.render ? column.render(value, row) : value
          return <td key={column.id || column.key}>{rendered === null || rendered === undefined ? '—' : (typeof rendered === 'number' ? formatNumber(rendered, column.digits ?? 3) : rendered)}</td>
        })}
      </tr>)}</tbody>
    </table>
  </div>
}

function LoadState({ loading, error, empty = false, loadingText = 'Loading saved results…', children }) {
  if (loading) return <div className="loading" role="status"><span className="spinner" />{loadingText}</div>
  if (error) return <div className="error-state" role="alert"><AlertTriangle size={18} />{error}</div>
  if (empty) return <div className="empty-state compact">No saved result is available.</div>
  return children
}

function SectionHeading({ eyebrow, title, description }) {
  return <div className="section-heading">
    <div><span className="eyebrow">{eyebrow}</span><h3>{title}</h3></div>
    <p>{description}</p>
  </div>
}

function PageTabs({ label, tabs }) {
  const [active, setActive] = useState(tabs[0]?.id)
  const baseId = useId()
  const handleKeyDown = (event, index) => {
    let nextIndex
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') nextIndex = (index + 1) % tabs.length
    if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') nextIndex = (index - 1 + tabs.length) % tabs.length
    if (event.key === 'Home') nextIndex = 0
    if (event.key === 'End') nextIndex = tabs.length - 1
    if (nextIndex === undefined) return
    event.preventDefault()
    setActive(tabs[nextIndex].id)
    event.currentTarget.parentElement?.querySelectorAll('[role="tab"]')[nextIndex]?.focus()
  }
  const selected = tabs.find((tab) => tab.id === active) || tabs[0]
  return <>
    <div className="tab-list" role="tablist" aria-label={label}>
      {tabs.map((tab, index) => <button
        key={tab.id}
        id={`${baseId}-tab-${tab.id}`}
        className="tab-button"
        type="button"
        role="tab"
        aria-selected={selected.id === tab.id}
        aria-controls={`${baseId}-panel`}
        tabIndex={selected.id === tab.id ? 0 : -1}
        onClick={() => setActive(tab.id)}
        onKeyDown={(event) => handleKeyDown(event, index)}
      >{tab.label}</button>)}
    </div>
    <div className="tab-panel" id={`${baseId}-panel`} role="tabpanel" aria-labelledby={`${baseId}-tab-${selected.id}`} tabIndex={0}>
      {selected.content}
    </div>
  </>
}

function ConfusionMatrix({ title, row }) {
  if (!row) return null
  const max = Math.max(row.tn, row.fp, row.fn, row.tp, 1)
  const cellClass = (value) => Number(value) / max >= 0.65 ? 'matrix-cell strong' : 'matrix-cell'
  return <article className="card confusion-card">
    <div className="card-heading"><h3>{title}</h3><span className="pill neutral">n = {Number(row.records).toLocaleString()} · threshold {Number(row.threshold).toFixed(3)}</span></div>
    <div className="table-scroll matrix-scroll">
      <table className="confusion-table">
        <caption>Rows are actual classes; columns are predicted classes.</caption>
        <thead><tr><th scope="col">Actual \ Predicted</th><th scope="col">Retained (0)</th><th scope="col">Churn (1)</th></tr></thead>
        <tbody>
          <tr><th scope="row">Retained (0)</th><td className={cellClass(row.tn)}><strong>{Number(row.tn).toLocaleString()}</strong><span>True negative</span></td><td className={cellClass(row.fp)}><strong>{Number(row.fp).toLocaleString()}</strong><span>False positive</span></td></tr>
          <tr><th scope="row">Churn (1)</th><td className={cellClass(row.fn)}><strong>{Number(row.fn).toLocaleString()}</strong><span>False negative</span></td><td className={cellClass(row.tp)}><strong>{Number(row.tp).toLocaleString()}</strong><span>True positive</span></td></tr>
        </tbody>
      </table>
    </div>
  </article>
}

function Overview() {
  const overview = useApi('/api/overview')
  const holdoutResult = useApi('/api/model/holdout')
  const dataset = useApi('/api/dataset/summary')
  const loading = overview.loading || holdoutResult.loading || dataset.loading
  const error = overview.error || holdoutResult.error || dataset.error
  if (loading || error) return <LoadState loading={loading} error={error} loadingText="Loading overview…" />
  const data = overview.data
  const distribution = [
    { name: 'Non-churn', value: data.class_distribution.retained, fill: CHART_COLORS.teal },
    { name: 'Churn', value: data.class_distribution.churn, fill: CHART_COLORS.orange },
  ]
  const total = distribution.reduce((sum, item) => sum + item.value, 0)
  const defaultMetrics = data.validation_default
  const selectedMetrics = data.validation_cost_sensitive
  const nested = data.nested_validation_mean
  const holdout = data.holdout_cost_comparison
  const holdoutRows = holdoutResult.data?.metrics || []
  const primaryHoldout = holdoutRows.find((row) => row.evaluation === 'full_holdout' && row.threshold === SELECTED_THRESHOLD)
  const holdoutDefault = holdoutRows.find((row) => row.evaluation === 'full_holdout' && row.threshold === DEFAULT_THRESHOLD)
  const partitions = dataset.data
  return <>
    <PageHeader eyebrow="Decision-support summary" title="Retention analytics overview" description="Prioritize human-reviewed retention outreach using historical customer signals; training, validation, nested validation, and final holdout evidence remain separate." />
    <div className="kpi-grid">
      <MetricCard label="Primary holdout recall" value={primaryHoldout ? primaryHoldout.recall.toFixed(3) : '—'} detail="Full 571 records · frozen threshold 0.215" icon={Target} />
      <MetricCard label="Primary holdout ROC-AUC" value={primaryHoldout ? primaryHoldout.roc_auc.toFixed(3) : '—'} detail="Threshold-independent ranking · n = 571" icon={Activity} />
      <MetricCard label="Selected model" value={data.selected_model} detail="Random Forest · validation-selected" tone="teal" icon={Gauge} />
      <MetricCard label="Holdout cost reduction" value={`${holdout.reduction.toLocaleString()} NIS`} detail={`${holdout.reduction_percent.toFixed(2)}% vs threshold 0.500`} icon={CheckCircle2} />
    </div>
    <div className="dashboard-grid">
      <ChartCard title="Training partition class balance" description={`Training data only · n = ${total.toLocaleString()} · Churn = target class 1`} height={330}>
        <div className="donut-container">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie data={distribution} dataKey="value" nameKey="name" innerRadius={68} outerRadius={104} paddingAngle={3}>
                {distribution.map((item) => <Cell key={item.name} fill={item.fill} />)}
              </Pie>
              <Tooltip formatter={(value, name) => [`${Number(value).toLocaleString()} (${((value / total) * 100).toFixed(1)}%)`, name]} />
              <Legend verticalAlign="bottom" height={48} formatter={(name) => {
                const item = distribution.find((entry) => entry.name === name)
                return `${name}: ${item.value.toLocaleString()} (${((item.value / total) * 100).toFixed(1)}%)`
              }} />
            </PieChart>
          </ResponsiveContainer>
          <div className="donut-center" aria-hidden="true"><strong>{total.toLocaleString()}</strong><span>training rows</span></div>
        </div>
      </ChartCard>
      <article className="card model-selection-card">
        <div className="card-heading"><h3>Why Random Forest?</h3><span className="pill success">Validation selected</span></div>
        <h4>{data.selected_model}</h4>
        <p>It led the tuned candidates on group-aware validation F1 and recall at the 0.500 reference threshold. The 0.215 decision threshold was then selected separately using validation cost; holdout results did not influence either choice.</p>
        <dl className="config-list">
          <div><dt>Estimators</dt><dd>{data.model_config['model__n_estimators']}</dd></div>
          <div><dt>Max features</dt><dd>{data.model_config['model__max_features']}</dd></div>
          <div><dt>Class weight</dt><dd>{data.model_config['model__class_weight']}</dd></div>
          <div><dt>Frozen threshold</dt><dd>{data.frozen_threshold.toFixed(3)}</dd></div>
        </dl>
        <NavLink className="text-link" to="/performance">Review model evidence <ChevronRight size={16} /></NavLink>
      </article>
    </div>
    <section className="section-block">
      <SectionHeading eyebrow="Development estimates" title="Validation results" description="Same development partition, distinct thresholds. These are not holdout estimates." />
      <div className="kpi-grid two">
        <MetricCard label="Validation · classifier predict() · 0.500 reference" value={`F1 ${defaultMetrics.f1.toFixed(3)}`} detail={`Recall ${defaultMetrics.recall.toFixed(3)} · hypothetical cost ${defaultMetrics.total_cost.toLocaleString()} NIS`} icon={Activity} />
        <MetricCard label={`Validation · score ≥ ${selectedMetrics.threshold.toFixed(3)}`} value={`F1 ${selectedMetrics.f1.toFixed(3)}`} detail={`Recall ${selectedMetrics.recall.toFixed(3)} · hypothetical cost ${selectedMetrics.total_cost.toLocaleString()} NIS`} tone="teal" icon={Gauge} />
      </div>
      <div className="notice">The 0.500 Overview reference uses group-aware out-of-fold classifier <code>predict()</code> labels. The simulator instead marks saved out-of-fold scores ≥ the chosen threshold as positive. Five scores equal exactly 0.500; this Random Forest predicts class 0 on those ties, while the simulator counts them as positive. This explains the different default FP/FN and cost; both are direct OOF results, not nested validation.</div>
      <article className="card nested-summary">
        <div><span className="eyebrow">Separate estimate</span><h3>Nested group-aware validation</h3><p>Outer-fold estimates reduce the optimism of direct threshold optimization.</p></div>
        <div className="nested-values"><span>Mean F1 <strong>{nested.f1.toFixed(3)}</strong></span><span>Mean recall <strong>{nested.recall.toFixed(3)}</strong></span><span>Mean ROC-AUC <strong>{nested.roc_auc.toFixed(3)}</strong></span><span>Mean AP <strong>{nested.average_precision.toFixed(3)}</strong></span></div>
      </article>
    </section>
    <section className="section-block">
      <SectionHeading eyebrow="Independent evaluation" title="Final holdout cost comparison" description="Full original holdout is primary; overlap sensitivity is supplementary." />
      <div className="holdout-highlight">
        <div><span>571-record primary holdout</span><strong>{holdout.default_cost.toLocaleString()} → {holdout.selected_cost.toLocaleString()} NIS</strong><small>At default 0.500 vs frozen 0.215 threshold</small></div>
        <div className="reduction-badge"><strong>{holdout.reduction.toLocaleString()} NIS</strong><span>{holdout.reduction_percent.toFixed(2)}% lower hypothetical cost</span></div>
      </div>
      <ChartCard title="Full holdout hypothetical cost by threshold" description="Saved aggregate evaluation · primary 571-record holdout" height={250}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={[
            { threshold: 'Default · 0.500', cost: holdoutDefault?.total_cost ?? holdout.default_cost },
            { threshold: 'Frozen · 0.215', cost: primaryHoldout?.total_cost ?? holdout.selected_cost },
          ]} margin={{ top: 8, right: 12, bottom: 8, left: 8 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="threshold" />
            <YAxis tickFormatter={(value) => Number(value).toLocaleString()} />
            <Tooltip formatter={(value) => [`${Number(value).toLocaleString()} NIS`, 'Hypothetical cost']} />
            <Bar dataKey="cost" name="Hypothetical cost" radius={[5, 5, 0, 0]}>
              <Cell fill={CHART_COLORS.gray} />
              <Cell fill={CHART_COLORS.teal} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>
      <article className="card partition-summary">
        <div className="card-heading"><h3>Dataset partitions</h3><span className="pill neutral">Original split preserved</span></div>
        <div className="partition-counts">
          <span><strong>{partitions.original_records.toLocaleString()}</strong>source rows</span>
          <span><strong>{partitions.cleaned_records.toLocaleString()}</strong>after cleaning</span>
          <span><strong>{partitions.training_records.toLocaleString()}</strong>development rows</span>
          <span><strong>{partitions.held_out_records.toLocaleString()}</strong>primary holdout rows</span>
        </div>
      </article>
      <p className="subtle-note">The frozen threshold was selected on development data and was not changed after holdout results. Three overlapping reduced-feature profiles are documented; the 568-record subset is sensitivity evidence only.</p>
    </section>
  </>
}

function FormField({ name, value, onChange }) {
  const field = predictionFields[name]
  const helpId = `${name}-help`
  const onInvalid = (event) => {
    const input = event.currentTarget
    const message = input.validity.valueMissing
      ? `${field.label} is required.`
      : input.validity.rangeUnderflow
        ? `Enter a value of at least ${field.min}.`
        : input.validity.rangeOverflow
          ? `Enter a value no greater than ${field.max}.`
          : input.validity.stepMismatch ? 'Enter a whole number.' : ''
    input.setCustomValidity(message)
  }
  return <div className="form-field">
    <label htmlFor={name}>{field.label}</label>
    {field.options
      ? <select id={name} name={name} value={value} onChange={(event) => onChange(name, event.target.value)} aria-describedby={helpId} required>
        {field.options.map(([optionValue, label]) => <option key={optionValue} value={optionValue}>{label}</option>)}
      </select>
      : <input id={name} name={name} type="number" value={value} min={field.min} max={field.max} step="1" required
        onChange={(event) => onChange(name, event.target.value)} onInvalid={onInvalid}
        onInput={(event) => event.currentTarget.setCustomValidity('')} aria-describedby={helpId} />}
    <small id={helpId}>{field.description}{field.unit ? ` Unit: ${field.unit}.` : ''} Range: {field.options ? field.options.map(([key]) => key).join(' or ') : `${field.min}–${field.max}`}.</small>
  </div>
}

function Prediction() {
  const [form, setForm] = useState(defaults)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const formRef = useRef(null)
  const clearCustomValidity = () => formRef.current?.querySelectorAll('input').forEach((input) => input.setCustomValidity(''))
  const resetForm = () => {
    clearCustomValidity()
    setForm(defaults)
    setResult(null)
    setError('')
  }
  const loadExample = (values) => {
    clearCustomValidity()
    setForm(values)
    setResult(null)
    setError('')
  }
  const update = (key, value) => {
    setForm((previous) => ({ ...previous, [key]: value === '' ? '' : Number(value) }))
    setResult(null)
    setError('')
  }
  const submit = async (event) => {
    event.preventDefault()
    setLoading(true)
    setError('')
    setResult(null)
    const payload = Object.fromEntries(PREDICTION_FIELDS.map((key) => [key, Number(form[key])]))
    try {
      setResult((await api.post('/api/predict', payload)).data)
    } catch (requestError) {
      setError(requestError.response?.data?.detail || requestError.message)
    } finally {
      setLoading(false)
    }
  }
  return <>
    <PageHeader eyebrow="Decision support" title="Customer prediction" description="Assess a genuinely new customer using exactly the ten approved model inputs. No holdout records are used here." />
    <div className="synthetic-tools">
      <div><strong>Synthetic examples</strong><span>Demonstration values only; not customer records.</span></div>
      {examples.map((example) => <button key={example.name} className="button secondary" type="button" onClick={() => loadExample(example.values)}>{example.name}</button>)}
    </div>
    <div className="prediction-grid">
      <form ref={formRef} className="card prediction-form" onSubmit={submit}>
        <div className="form-section">
          <div className="form-section-heading"><div><span className="eyebrow">4 approved fields</span><h3>Customer profile</h3></div></div>
          <div className="form-grid">{profileFields.map((name) => <FormField key={name} name={name} value={form[name]} onChange={update} />)}</div>
        </div>
        <div className="form-section">
          <div className="form-section-heading"><div><span className="eyebrow">6 approved fields</span><h3>Usage behavior</h3></div></div>
          <div className="form-grid">{usageFields.map((name) => <FormField key={name} name={name} value={form[name]} onChange={update} />)}</div>
        </div>
        <div className="form-actions">
          <button type="button" className="button secondary" onClick={resetForm}>Reset form</button>
          <button className="button primary" type="submit" disabled={loading}>{loading ? 'Assessing…' : 'Assess churn risk'}</button>
        </div>
        {error && <div className="error-state" role="alert"><AlertTriangle size={18} />{error}</div>}
      </form>
      <article className="card result-card" aria-live="polite">
        <div className="card-heading"><h3>Assessment result</h3>{result && <span className="pill neutral">{result.model_name}</span>}</div>
        {!result && <div className="empty-state"><Users size={30} /><p>Complete the form to generate a decision-support estimate.</p><small>The frozen model is not updated by this assessment.</small></div>}
        {result && <>
          <div className={`risk-banner ${result.predicted_class ? 'danger' : 'success'}`}>
            <span>{result.predicted_class ? 'Retention review suggested' : 'Standard monitoring'}</span><strong>{result.predicted_label}</strong>
          </div>
          <div className="risk-score"><strong>{result.risk_score.toFixed(3)}</strong><span>Uncalibrated score on a 0–1 scale · not a churn probability</span></div>
          <div className="score-meter" role="img" aria-label={`Uncalibrated model score ${result.risk_score.toFixed(3)} on a 0 to 1 scale; threshold ${result.classification_threshold}`}>
            <div className="score-fill" style={{ width: `${Math.min(100, Math.max(0, result.risk_score * 100))}%` }} />
            <span className="threshold-marker" style={{ left: `${result.classification_threshold * 100}%` }} />
          </div>
          <div className="meter-labels"><span>0 score</span><span>Threshold {result.classification_threshold.toFixed(3)}</span><span>1 score</span></div>
          <dl className="result-details">
            <div><dt>Predicted class</dt><dd>{result.predicted_label}</dd></div>
            <div><dt>Frozen decision threshold</dt><dd>{result.classification_threshold.toFixed(3)}</dd></div>
            <div><dt>Score calibration</dt><dd>Not calibrated</dd></div>
          </dl>
          <div className="recommendation"><strong>Suggested next step</strong><p>{result.predicted_class ? 'Prioritize a human retention review; confirm customer context and offer eligibility before action.' : 'Continue standard monitoring. Do not treat this score as a guarantee of future behavior.'}</p></div>
        </>}
      </article>
    </div>
    <p className="subtle-note">The displayed score is an uncalibrated model output. Use it as one decision-support signal, not as a reliable probability or an automated customer-treatment decision.</p>
  </>
}

function PlotCard({ title, plot, alt, description }) {
  const src = `${API_BASE_URL}/api/plots/${plot}`
  return <article className="card plot-card">
    <div className="card-heading"><h3>{title}</h3>{description && <p>{description}</p>}</div>
    <a className="plot-link" href={src} target="_blank" rel="noreferrer" aria-label={`Open full-size ${title}`}>
      <img src={src} alt={alt} loading="lazy" />
    </a>
  </article>
}

function meanOf(rows, key) {
  const values = rows.map((row) => Number(row[key])).filter(Number.isFinite)
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null
}

function Performance() {
  const comparison = useApi('/api/model/comparison')
  const baseline = useApi('/api/experiments/baseline')
  const nested = useApi('/api/experiments/nested-validation')
  const holdout = useApi('/api/model/holdout')
  const overview = useApi('/api/overview')
  const loading = comparison.loading || baseline.loading || nested.loading || holdout.loading || overview.loading
  const error = comparison.error || baseline.error || nested.error || holdout.error || overview.error
  if (loading || error) return <LoadState loading={loading} error={error} loadingText="Loading saved performance evidence…" />
  const nestedRows = nested.data || []
  const holdoutRows = holdout.data?.metrics || []
  const nestedMeans = ['f1', 'recall', 'roc_auc', 'average_precision', 'total_cost'].map((key) => ({
    key, label: formatColumn(key), value: meanOf(nestedRows, key),
  }))
  const primaryRows = holdoutRows.filter((row) => row.evaluation === 'full_holdout')
  const sensitivityRows = holdoutRows.filter((row) => row.evaluation === 'non_overlapping_holdout')
  const primaryDefault = primaryRows.find((row) => row.threshold === DEFAULT_THRESHOLD)
  const primarySelected = primaryRows.find((row) => row.threshold === SELECTED_THRESHOLD)
  const sensitivitySelected = sensitivityRows.find((row) => row.threshold === SELECTED_THRESHOLD)
  const comparisonRows = [
    { partition: 'Direct group-aware OOF validation', threshold: DEFAULT_THRESHOLD, records: 2279, f1: overview.data.validation_default.f1, recall: overview.data.validation_default.recall, cost: overview.data.validation_default.total_cost },
    { partition: 'Direct group-aware OOF validation', threshold: SELECTED_THRESHOLD, records: 2279, f1: overview.data.validation_cost_sensitive.f1, recall: overview.data.validation_cost_sensitive.recall, cost: overview.data.validation_cost_sensitive.total_cost },
    { partition: 'Nested group-aware validation · mean outer folds', threshold: overview.data.nested_validation_mean.threshold, records: '5 outer folds', f1: overview.data.nested_validation_mean.f1, recall: overview.data.nested_validation_mean.recall, cost: overview.data.nested_validation_mean.total_cost },
    { partition: 'Primary full holdout', threshold: SELECTED_THRESHOLD, records: primarySelected?.records, f1: primarySelected?.f1, recall: primarySelected?.recall, cost: primarySelected?.total_cost },
  ]
  const tabs = [
    {
      id: 'baselines',
      label: 'Baselines',
      content: <section className="section-block tab-section">
        <SectionHeading eyebrow="Training / validation" title="Baseline comparison" description="Saved group-aware baseline results; reference threshold 0.500. Initial models and the majority baseline are distinct from tuned candidates." />
        <ChartCard title="Baseline mean validation F1 · threshold 0.500" description="Actual rows from baseline_model_comparison.csv" height={330}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={baseline.data} margin={{ top: 8, right: 12, bottom: 40, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="model" angle={-18} textAnchor="end" interval={0} height={56} />
              <YAxis domain={[0, 1]} label={{ value: 'Mean F1', angle: -90, position: 'insideLeft' }} />
              <Tooltip formatter={(value) => [Number(value).toFixed(3), 'Mean validation F1']} />
              <Bar dataKey="f1_mean" name="Mean validation F1" radius={[4, 4, 0, 0]}>
                {baseline.data.map((row) => <Cell key={row.model} fill={row.model === 'Majority' ? CHART_COLORS.gray : CHART_COLORS.teal} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
        <TableCard title="Baseline results by model and configuration">
          <DataTable rows={baseline.data} columns={[
            { key: 'model' }, { key: 'variant', label: 'Experiment stage' },
            { key: 'scaled', label: 'Features', render: (value) => value ? 'Scaled' : 'Raw' },
            { key: 'n_features', label: 'Feature count' }, { key: 'f1_mean', label: 'Mean validation F1' },
            { key: 'auc_mean', label: 'Mean validation ROC-AUC' },
          ]} rowKey={(row) => `${row.model}-${row.variant}`} />
        </TableCard>
      </section>,
    },
    {
      id: 'tuned',
      label: 'Tuned models',
      content: <section className="section-block tab-section">
        <SectionHeading eyebrow="Model selection" title="Tuned validation comparison" description="Random Forest was selected on development evidence: strongest tuned F1 at the 0.500 reference threshold, with threshold selection performed separately on validation data." />
        <div className="notice selected-model-note"><strong>Selected candidate: Random Forest.</strong> The frozen configuration uses 100 estimators, max_features 0.7, balanced class weights, max_depth=None, min_samples_leaf=1, and random_state 42.</div>
        <ChartCard title="Tuned candidate F1 and recall · validation threshold 0.500" height={340}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={comparison.data} margin={{ top: 8, right: 12, bottom: 40, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="model" angle={-18} textAnchor="end" interval={0} height={56} />
              <YAxis domain={[0, 1]} />
              <Tooltip formatter={(value, name) => [Number(value).toFixed(3), name]} />
              <Legend verticalAlign="bottom" height={32} />
              <Bar dataKey="f1" name="Validation F1" radius={[4, 4, 0, 0]}>
                {comparison.data.map((row) => <Cell key={row.model} fill={row.model === 'Random Forest' ? CHART_COLORS.teal : CHART_COLORS.gray} />)}
              </Bar>
              <Bar dataKey="recall" name="Validation recall" fill={CHART_COLORS.orange} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
        <TableCard title="Tuned candidates · threshold 0.500 validation comparison">
          <DataTable rows={comparison.data} columns={[
            { key: 'model' }, { key: 'variant', label: 'Configuration' }, { key: 'n_features', label: 'Feature count' },
            { key: 'f1', label: 'Validation F1' }, { key: 'recall', label: 'Validation recall' }, { key: 'roc_auc', label: 'Validation ROC-AUC' },
            { key: 'average_precision', label: 'Validation average precision' }, { key: 'total_cost', label: 'Validation cost (NIS)' },
          ]} rowKey={(row) => row.model} />
        </TableCard>
      </section>,
    },
    {
      id: 'nested',
      label: 'Nested validation',
      content: <section className="section-block tab-section">
        <SectionHeading eyebrow="Independent development estimate" title="Nested group-aware validation" description="Each model and threshold was selected inside its outer training partition, then evaluated on that fold's untouched outer validation rows." />
        <div className="kpi-grid nested-kpis">{nestedMeans.map((metric) => <MetricCard key={metric.key} label={`Mean outer ${metric.label.toLowerCase()}`} value={metric.key === 'total_cost' ? `${formatNumber(metric.value, 0)} NIS` : metric.value?.toFixed(3)} detail="Five saved outer folds" icon={Activity} />)}</div>
        <TableCard title="Outer-fold estimates · selected threshold recorded per fold">
          <DataTable rows={nestedRows} columns={[
            { key: 'outer_fold', label: 'Outer fold' }, { key: 'threshold', label: 'Outer threshold' },
            { key: 'f1', label: 'Outer F1' }, { key: 'recall', label: 'Outer recall' }, { key: 'roc_auc', label: 'Outer ROC-AUC' },
            { key: 'average_precision', label: 'Outer average precision' }, { key: 'total_cost', label: 'Outer cost (NIS)' },
          ]} rowKey={(row) => row.outer_fold} />
        </TableCard>
      </section>,
    },
    {
      id: 'holdout',
      label: 'Final holdout',
      content: <section className="section-block tab-section">
        <SectionHeading eyebrow="Student-authorized evaluation" title="Final holdout" description="The full 571-record holdout is the primary evaluation. The 568-record non-overlap subset is supplementary sensitivity evidence only." />
        <div className="notice">The model and threshold were frozen before evaluation. Aggregate results only are shown; no instructor approval is claimed and no individual holdout records are exposed.</div>
        <TableCard title="Holdout metrics · threshold and evaluation set shown per row">
          <DataTable rows={[...primaryRows, ...sensitivityRows]} columns={[
            { key: 'evaluation', label: 'Evaluation set', render: (value) => value === 'full_holdout' ? 'Primary full holdout' : 'Supplementary non-overlap' },
            { key: 'threshold' }, { key: 'records' }, { key: 'accuracy' }, { key: 'precision' },
            { key: 'recall' }, { key: 'f1' }, { key: 'roc_auc', label: 'ROC-AUC' },
            { key: 'pr_auc', label: 'PR-AUC (Average Precision)' },
            { key: 'tn', label: 'TN' }, { key: 'fp', label: 'FP' }, { key: 'fn', label: 'FN' }, { key: 'tp', label: 'TP' },
            { key: 'total_cost', label: 'Cost (NIS)' },
          ]} rowKey={(row) => `${row.evaluation}-${row.threshold}`} />
        </TableCard>
        <SectionHeading eyebrow="Threshold-matched context" title="Validation versus holdout" description="Direct OOF validation, nested outer-fold means, and the full holdout are labeled separately; the final holdout was not used to select the model or threshold." />
        <TableCard title="Development estimates versus independent primary holdout">
          <DataTable rows={comparisonRows} columns={[
            { key: 'partition', label: 'Evaluation partition' }, { key: 'threshold' }, { key: 'records', label: 'Rows / folds' },
            { key: 'f1' }, { key: 'recall' }, { key: 'cost', label: 'Hypothetical cost (NIS)' },
          ]} />
        </TableCard>
        <div className="grid-two confusion-grid">
          <ConfusionMatrix title="Primary holdout · default threshold" row={primaryDefault} />
          <ConfusionMatrix title="Primary holdout · frozen cost-aware threshold" row={primarySelected} />
          <ConfusionMatrix title="Supplementary non-overlap · frozen threshold" row={sensitivitySelected} />
        </div>
        <div className="plot-grid">
          <PlotCard title="Primary holdout ROC and precision-recall curves" plot="holdout-full-curves" alt="Saved ROC and precision-recall curves for the full holdout" description="Original saved evaluation plot; PR-AUC is scikit-learn Average Precision." />
          <PlotCard title="Supplementary non-overlap ROC and precision-recall curves" plot="holdout-subset-curves" alt="Saved ROC and precision-recall curves for the non-overlap sensitivity subset" description="Sensitivity evidence only; not the primary evaluation." />
        </div>
      </section>,
    },
  ]
  return <>
    <PageHeader eyebrow="Measured evidence" title="Model performance" description="Baseline, tuned validation, nested validation, and final holdout results are separately tabbed and labeled with their thresholds." />
    <PageTabs label="Model performance evidence" tabs={tabs} />
  </>
}

function Decision() {
  const [threshold, setThreshold] = useState(SELECTED_THRESHOLD)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const thresholds = useApi('/api/experiments/threshold')
  const holdout = useApi('/api/model/holdout')
  useEffect(() => {
    const controller = new AbortController()
    api.post('/api/threshold/simulate', { threshold }, { signal: controller.signal })
      .then((response) => {
        setResult(response.data)
        setError('')
      })
      .catch((requestError) => {
        if (!controller.signal.aborted) setError(requestError.response?.data?.detail || requestError.message)
      })
    return () => controller.abort()
  }, [threshold])
  const currentResult = Math.abs((result?.threshold ?? -1) - threshold) < 1e-8 ? result : null
  const thresholdRows = thresholds.data || []
  const holdoutRows = (holdout.data?.metrics || []).filter((row) => row.evaluation === 'full_holdout' || (row.evaluation === 'non_overlapping_holdout' && row.threshold === SELECTED_THRESHOLD))
  return <>
    <PageHeader eyebrow="Validation-only simulator" title="Decision & cost analysis" description="Simulate thresholds on saved out-of-fold scores; a score ≥ threshold is positive. This does not update the frozen production threshold." />
    <div className="assumption-banner"><strong>Hypothetical business costs</strong><span>False positive (FP) = 20 NIS</span><span>False negative (FN) = 200 NIS</span></div>
    <div className="grid-two decision-grid">
      <article className="card simulator-card">
        <div className="card-heading"><h3>Threshold simulator</h3><span className="pill neutral">Validation predictions only</span></div>
        <label className="slider-label" htmlFor="decision-threshold">Simulated decision threshold <strong>{threshold.toFixed(3)}</strong></label>
        <input id="decision-threshold" className="slider" type="range" min="0.05" max="0.95" step="0.005" value={threshold}
          onChange={(event) => { setError(''); setThreshold(Number(event.target.value)) }} />
        <div className="meter-labels"><span>0.050</span><span>0.950</span></div>
        <button className="button secondary reset-threshold" type="button" onClick={() => { setError(''); setThreshold(SELECTED_THRESHOLD) }}>Reset to selected 0.215</button>
        {error && <div className="error-state" role="alert"><AlertTriangle size={18} />{error}</div>}
        {currentResult && <div className="kpi-grid small simulator-metrics">
          <MetricCard label="Precision" value={currentResult.precision.toFixed(3)} />
          <MetricCard label="Recall" value={currentResult.recall.toFixed(3)} />
          <MetricCard label="False positives" value={currentResult.fp} />
          <MetricCard label="False negatives" value={currentResult.fn} />
        </div>}
      </article>
      <ChartCard title="Validation cost by threshold" description="Saved out-of-fold predictions · hypothetical total cost (NIS)" height={360}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={thresholdRows} margin={{ top: 18, right: 20, bottom: 8, left: 4 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis type="number" dataKey="threshold" domain={[0.05, 0.95]} tickFormatter={(value) => Number(value).toFixed(2)} />
            <YAxis tickFormatter={(value) => Number(value).toLocaleString()} />
            <Tooltip labelFormatter={(value) => `Threshold ${Number(value).toFixed(3)}`} formatter={(value) => [`${Number(value).toLocaleString()} NIS`, 'Validation cost']} />
            <ReferenceLine x={SELECTED_THRESHOLD} stroke="#0f766e" strokeDasharray="5 4" label={{ value: 'Selected 0.215', position: 'insideTopLeft', fill: '#0f766e', fontSize: 11 }} />
            <ReferenceLine x={DEFAULT_THRESHOLD} stroke="#e8794a" strokeDasharray="5 4" label={{ value: 'Default 0.500', position: 'insideTopRight', fill: '#c2410c', fontSize: 11 }} />
            <Line type="monotone" dataKey="total_cost" name="Hypothetical validation cost" stroke="#0f766e" strokeWidth={2.5} dot={false} activeDot={{ r: 4 }} />
          </LineChart>
        </ResponsiveContainer>
      </ChartCard>
    </div>
    <ChartCard title="Validation precision–recall trade-off by threshold" description="Saved out-of-fold validation metrics; reference lines mark the default and frozen decision thresholds." height={360} className="decision-pr-chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={thresholdRows} margin={{ top: 18, right: 20, bottom: 64, left: 8 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis type="number" dataKey="threshold" domain={[0.05, 0.95]} tickFormatter={(value) => Number(value).toFixed(2)} height={56} label={{ value: 'Decision threshold', position: 'insideBottom', offset: 10 }} />
          <YAxis domain={[0, 1]} label={{ value: 'Score', angle: -90, position: 'insideLeft' }} />
          <Tooltip labelFormatter={(value) => `Threshold ${Number(value).toFixed(3)}`} formatter={(value, name) => [Number(value).toFixed(3), name]} />
          <Legend verticalAlign="bottom" height={64} wrapperStyle={{ left: 0, right: 0, width: '100%', boxSizing: 'border-box', paddingTop: 12 }} />
          <ReferenceLine x={SELECTED_THRESHOLD} stroke={CHART_COLORS.teal} strokeDasharray="5 4" label={{ value: 'Frozen 0.215', position: 'insideBottomRight', fill: CHART_COLORS.teal, fontSize: 11 }} />
          <ReferenceLine x={DEFAULT_THRESHOLD} stroke={CHART_COLORS.orange} strokeDasharray="5 4" label={{ value: 'Default 0.500', position: 'insideBottomLeft', fill: CHART_COLORS.orange, fontSize: 11 }} />
          <Line type="monotone" dataKey="precision" name="Validation precision" stroke={CHART_COLORS.orange} strokeWidth={2.5} dot={false} />
          <Line type="monotone" dataKey="recall" name="Validation recall" stroke={CHART_COLORS.teal} strokeWidth={2.5} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </ChartCard>
    {currentResult && <section className="section-block">
      <div className="section-heading"><div><span className="eyebrow">Current simulation</span><h3>Precision–recall and cost at {threshold.toFixed(3)}</h3></div><p>Simulation output is based on validation OOF predictions; it is not a new holdout evaluation.</p></div>
      <div className="kpi-grid">
        <MetricCard label="Simulated threshold" value={currentResult.threshold.toFixed(3)} detail="Temporary simulator setting" icon={Gauge} />
        <MetricCard label="F1" value={currentResult.f1.toFixed(3)} detail="Validation estimate" icon={Activity} />
        <MetricCard label="Total hypothetical cost" value={`${currentResult.total_cost.toLocaleString()} NIS`} detail="20 × FP + 200 × FN" tone="teal" icon={BarChart3} />
        <MetricCard label="Cost per customer" value={`${currentResult.cost_per_customer.toFixed(2)} NIS`} detail="Validation records" icon={Users} />
      </div>
      <div className="notice"><strong>Frozen production threshold: 0.215.</strong> Moving the simulator does not modify the selected model, saved artifact, or production threshold.</div>
    </section>}
    <LoadState loading={thresholds.loading} error={thresholds.error} empty={!thresholdRows.length} loadingText="Loading saved threshold curve…" />
    <section className="section-block">
      <SectionHeading eyebrow="Independent locked evaluation" title="Holdout cost comparison" description="These saved aggregate results are reported for context only. Holdout metrics never drive the validation simulator or threshold selection." />
      {holdout.loading ? <LoadState loading loadingText="Loading aggregate holdout results…" /> : holdout.error ? <LoadState error={holdout.error} /> : <TableCard title="Primary holdout and supplementary overlap sensitivity">
        <DataTable rows={holdoutRows} columns={[
          { key: 'evaluation', label: 'Evaluation set', render: (value) => value === 'full_holdout' ? 'Primary full holdout' : 'Supplementary non-overlap' },
          { key: 'threshold' }, { key: 'records' }, { key: 'precision' }, { key: 'recall' }, { key: 'f1' },
          { key: 'fp' }, { key: 'fn' }, { key: 'total_cost', label: 'Hypothetical cost (NIS)' },
          { key: 'total_cost', id: 'cost-per-customer', label: 'Cost per customer (NIS)', render: (value, row) => `${(Number(value) / Number(row.records)).toFixed(2)} NIS` },
        ]} rowKey={(row) => `${row.evaluation}-${row.threshold}`} />
      </TableCard>}
    </section>
  </>
}

function ComplexityChart({ rows, model }) {
  const values = (Array.isArray(rows) ? rows : []).filter((row) => row.model === model).map((row) => ({ ...row, parameter_value: String(row.value ?? 'None') }))
  if (!values.length) return null
  return <ChartCard title={`${model} · validation-only complexity`} description={`Tested ${formatColumn(values[0].parameter.replace('model__', ''))} values`} height={320}>
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={values} margin={{ top: 8, right: 12, bottom: 24, left: 2 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="parameter_value" angle={-22} textAnchor="end" interval="preserveStartEnd" height={54} />
        <YAxis domain={[0, 1]} tickFormatter={(value) => Number(value).toFixed(1)} />
        <Tooltip formatter={(value, name) => [Number(value).toFixed(3), name]} labelFormatter={(value) => `Value: ${value}`} />
        <Legend verticalAlign="bottom" height={28} />
        <Line type="monotone" dataKey="f1" name="Validation F1" stroke={CHART_COLORS.teal} strokeWidth={2} />
        <Line type="monotone" dataKey="roc_auc" name="Validation ROC-AUC" stroke={CHART_COLORS.orange} strokeWidth={2} />
      </LineChart>
    </ResponsiveContainer>
  </ChartCard>
}

function Experiments() {
  const baseline = useApi('/api/experiments/baseline')
  const scaling = useApi('/api/experiments/scaling')
  const selection = useApi('/api/experiments/feature-selection')
  const tuning = useApi('/api/experiments/tuning')
  const scratch = useApi('/api/experiments/knn-scratch')
  const learning = useApi('/api/experiments/learning-curves')
  const complexity = useApi('/api/experiments/complexity')
  const [trialModel, setTrialModel] = useState('All models')
  const [trialSort, setTrialSort] = useState('mean_fit_f1')
  const [trialPage, setTrialPage] = useState(1)
  const all = [baseline, scaling, selection, tuning, scratch, learning, complexity]
  const loading = all.some((item) => item.loading)
  const error = all.find((item) => item.error)?.error
  const tuningRows = useMemo(() => Array.isArray(tuning.data) ? tuning.data : [], [tuning.data])
  const models = useMemo(() => [...new Set(tuningRows.map((row) => row.model))].sort(), [tuningRows])
  const filteredTrials = useMemo(() => tuningRows
    .filter((row) => trialModel === 'All models' || row.model === trialModel)
    .sort((left, right) => {
      if (trialSort === 'model') return left.model.localeCompare(right.model) || Number(left.configuration) - Number(right.configuration)
      return Number(right[trialSort] || 0) - Number(left[trialSort] || 0)
    }), [tuningRows, trialModel, trialSort])
  const trialsPerPage = 10
  const trialPageCount = Math.max(1, Math.ceil(filteredTrials.length / trialsPerPage))
  const visibleTrials = filteredTrials.slice((trialPage - 1) * trialsPerPage, trialPage * trialsPerPage)
  const latestLearning = (learning.data || []).at(-1)
  const learningGap = latestLearning ? latestLearning.train_f1_mean - latestLearning.validation_f1_mean : null
  const scalingComparison = useMemo(() => {
    const grouped = new Map()
    for (const row of scaling.data || []) {
      const current = grouped.get(row.model) || { model: row.model }
      current[row.scaled ? 'scaled_f1' : 'raw_f1'] = row.f1_mean
      grouped.set(row.model, current)
    }
    return [...grouped.values()]
  }, [scaling.data])
  const selectionComparison = useMemo(() => {
    const grouped = new Map()
    for (const row of selection.data || []) {
      const current = grouped.get(row.model) || { model: row.model }
      current[row.variant === 'all' ? 'all_f1' : 'selected_f1'] = row.f1_mean
      grouped.set(row.model, current)
    }
    return [...grouped.values()]
  }, [selection.data])
  if (loading || error) return <LoadState loading={loading} error={error} loadingText="Loading experiment tables…" />
  const tabs = [
    {
      id: 'preprocessing',
      label: 'Preprocessing & features',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Feature preprocessing" title="Scaling experiment" description="Paired raw and scaled configurations for KNN and SVM; results are saved mean validation metrics over the same group-aware folds." />
        <ChartCard title="Mean validation F1 · raw versus scaled" description="Model names are grouped; bars show the saved ten-feature configurations." height={330}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={scalingComparison} margin={{ top: 8, right: 20, bottom: 12, left: 4 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="model" />
              <YAxis domain={[0, 1]} label={{ value: 'Mean validation F1', angle: -90, position: 'insideLeft' }} />
              <Tooltip formatter={(value, name) => [Number(value).toFixed(3), name]} />
              <Legend verticalAlign="bottom" height={32} />
              <Bar dataKey="raw_f1" name="Raw features" fill={CHART_COLORS.gray} radius={[4, 4, 0, 0]} />
              <Bar dataKey="scaled_f1" name="Scaled features" fill={CHART_COLORS.teal} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
        <TableCard title="Scaling experiment labels and results">
          <DataTable rows={scaling.data} columns={[
            { key: 'model' }, { key: 'variant', label: 'Experiment configuration' },
            { key: 'scaled', label: 'Feature scaling', render: (value) => value ? 'Scaled' : 'Raw' },
            { key: 'n_features', label: 'Feature count' }, { key: 'f1_mean', label: 'Mean validation F1' },
            { key: 'auc_mean', label: 'Mean validation ROC-AUC' },
          ]} rowKey={(row) => `${row.model}-${row.variant}`} />
        </TableCard>
        <p className="insight"><strong>Interpretation:</strong> large usage-scale differences affect distance- and margin-based learners. Scaling improved saved KNN and SVM validation results; raw SVM missed churn at the default classifier threshold despite a non-constant ranking.</p>
        <SectionHeading eyebrow="Input selection" title="All features versus selected features" description="The saved comparison tests ten approved inputs against the selected eight-feature profile with the same model-specific setup." />
        <ChartCard title="Validation F1 · ten inputs versus selected eight" height={320}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={selectionComparison} margin={{ top: 8, right: 20, bottom: 12, left: 4 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="model" />
              <YAxis domain={[0, 1]} />
              <Tooltip formatter={(value, name) => [Number(value).toFixed(3), name]} />
              <Legend verticalAlign="bottom" height={32} />
              <Bar dataKey="all_f1" name="All 10 features" fill={CHART_COLORS.gray} radius={[4, 4, 0, 0]} />
              <Bar dataKey="selected_f1" name="Selected 8 features" fill={CHART_COLORS.teal} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
        <TableCard title="Feature-selection configurations">
          <DataTable rows={selection.data} columns={[
            { key: 'model' }, { key: 'variant', label: 'Feature profile' }, { key: 'scaled', label: 'Feature scaling', render: (value) => value ? 'Scaled' : 'Raw' },
            { key: 'n_features', label: 'Feature count' }, { key: 'f1_mean', label: 'Mean validation F1' },
            { key: 'auc_mean', label: 'Mean validation ROC-AUC' },
          ]} rowKey={(row) => `${row.model}-${row.variant}`} />
        </TableCard>
        <p className="subtle-note">The reduced-feature profile did not improve the saved KNN or logistic-regression F1. The ten-feature model remains selected; no overlap profile was treated as an approved deployment feature set.</p>
      </div>,
    },
    {
      id: 'tuning',
      label: `Hyperparameter tuning (${tuningRows.length})`,
      content: <div className="tab-section">
        <SectionHeading eyebrow="Candidate search" title="Hyperparameter tuning" description="All saved configurations are available below. Mean fitting-CV scores describe search results and are not independent generalization estimates." />
        <div className="filter-bar">
          <label>Filter by model
            <select value={trialModel} onChange={(event) => { setTrialPage(1); setTrialModel(event.target.value) }}>
              <option>All models</option>{models.map((model) => <option key={model}>{model}</option>)}
            </select>
          </label>
          <label>Sort by
            <select value={trialSort} onChange={(event) => { setTrialPage(1); setTrialSort(event.target.value) }}>
              <option value="mean_fit_f1">Mean fitting F1 · high to low</option>
              <option value="mean_fit_recall">Mean fitting recall · high to low</option>
              <option value="mean_fit_roc_auc">Mean fitting ROC-AUC · high to low</option>
              <option value="mean_fit_average_precision">Mean fitting average precision · high to low</option>
              <option value="model">Model and configuration</option>
            </select>
          </label>
          <span aria-live="polite">{filteredTrials.length} matching saved configurations</span>
        </div>
        <TableCard title={`Saved tuning trials · page ${trialPage} of ${trialPageCount}`}>
          <DataTable rows={visibleTrials} columns={[
            { key: 'model' }, { key: 'configuration', label: 'Configuration ID' },
            { key: 'params', label: 'Hyperparameters', render: (value) => <details className="tuning-details"><summary>Inspect configuration</summary><code className="tuning-params">{value}</code></details> },
            { key: 'mean_fit_f1', label: 'Mean fitting F1' }, { key: 'std_fit_f1', label: 'F1 SD' },
            { key: 'mean_fit_recall', label: 'Mean fitting recall' }, { key: 'mean_fit_roc_auc', label: 'Mean fitting ROC-AUC' },
            { key: 'mean_fit_average_precision', label: 'Mean fitting average precision' },
          ]} rowKey={(row) => `${row.model}-${row.configuration}`} />
          <div className="pagination">
            <button className="button secondary" type="button" onClick={() => setTrialPage((page) => Math.max(1, page - 1))} disabled={trialPage === 1}>Previous</button>
            <span aria-live="polite">Page {trialPage} / {trialPageCount}</span>
            <button className="button secondary" type="button" onClick={() => setTrialPage((page) => Math.min(trialPageCount, page + 1))} disabled={trialPage >= trialPageCount}>Next</button>
          </div>
        </TableCard>
      </div>,
    },
    {
      id: 'learning',
      label: 'Learning & complexity',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Model capacity" title="Learning and complexity evidence" description="Learning curves include training and validation F1; saved complexity experiments contain validation metrics only." />
        <div className="grid-two">
          <ChartCard title="Learning curve · Random Forest" description="Training and validation F1 by available training rows" height={340}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={learning.data} margin={{ top: 12, right: 18, bottom: 20, left: 4 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="train_size" label={{ value: 'Training rows', position: 'insideBottom', offset: -10 }} />
                <YAxis domain={[0, 1]} label={{ value: 'F1', angle: -90, position: 'insideLeft' }} />
                <Tooltip formatter={(value) => Number(value).toFixed(3)} labelFormatter={(value) => `${Number(value).toLocaleString()} training rows`} />
                <Legend verticalAlign="bottom" height={28} />
                <Line dataKey="train_f1_mean" name="Training F1" stroke={CHART_COLORS.orange} strokeWidth={2} />
                <Line dataKey="validation_f1_mean" name="Validation F1" stroke={CHART_COLORS.teal} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </ChartCard>
          <article className="card insight-card"><span className="eyebrow">Saved learning-curve evidence</span><h3>Training and validation traces</h3>
            <p>At the largest saved size ({latestLearning?.train_size.toLocaleString()} rows), training F1 is {latestLearning?.train_f1_mean.toFixed(3)} and validation F1 is {latestLearning?.validation_f1_mean.toFixed(3)}; the observed gap is {learningGap?.toFixed(3)}.</p>
            <p>Complexity charts below show validation F1 and ROC-AUC only. They are not train-versus-validation gaps and do not establish overfitting on their own.</p>
          </article>
        </div>
        <div className="grid-two complexity-grid">
          {['Decision Tree', 'KNN', 'Random Forest'].map((model) => <ComplexityChart key={model} rows={complexity.data} model={model} />)}
        </div>
        <TableCard title="Saved validation-only model complexity configurations">
          <DataTable rows={complexity.data} columns={[
            { key: 'model' }, { key: 'parameter', label: 'Varied hyperparameter' }, { key: 'value', label: 'Tested value' },
            { key: 'train_or_validation', label: 'Evidence partition' }, { key: 'f1', label: 'Validation F1' },
            { key: 'accuracy', label: 'Validation accuracy' }, { key: 'roc_auc', label: 'Validation ROC-AUC' },
          ]} rowKey={(row) => `${row.model}-${row.parameter}-${row.value}`} />
        </TableCard>
      </div>,
    },
    {
      id: 'knn',
      label: 'KNN from scratch',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Implementation check" title="KNN from scratch" description="The NumPy implementation was compared with scikit-learn on the saved fold predictions using the same scaled inputs and settings." />
        <div className="notice">The verification uses k = 5, Euclidean distance, uniform voting, and matching scaled matrices. Decision agreement is an implementation check on these saved folds, not a claim that the algorithms have identical scores for every possible input.</div>
        <div className="kpi-grid">
          <MetricCard label="Pooled agreement" value={`${(scratch.data.find((row) => row.fold === 'pooled')?.agreement_pct ?? 0).toFixed(1)}%`} detail="Scratch versus scikit-learn decisions" tone="teal" icon={CheckCircle2} />
          <MetricCard label="Pooled accuracy" value={`${((scratch.data.find((row) => row.fold === 'pooled')?.scratch_accuracy ?? 0) * 100).toFixed(2)}%`} detail="Saved pooled validation predictions" icon={Target} />
          <MetricCard label="Pooled rows" value={formatNumber(scratch.data.find((row) => row.fold === 'pooled')?.n, 0)} detail="Five group-aware folds" icon={Users} />
        </div>
        <TableCard title="Fold-by-fold implementation verification">
          <DataTable rows={scratch.data} columns={[
            { key: 'fold', label: 'Fold' }, { key: 'n', label: 'Rows' },
            { key: 'scratch_accuracy', label: 'Scratch accuracy', render: (value) => `${(value * 100).toFixed(2)}%` },
            { key: 'sklearn_accuracy', label: 'Library accuracy', render: (value) => `${(value * 100).toFixed(2)}%` },
            { key: 'agreement_pct', label: 'Decision agreement', render: (value) => `${value.toFixed(1)}%` },
            { key: 'ties', label: 'Tied-neighbor cases' },
          ]} rowKey={(row) => String(row.fold)} />
        </TableCard>
      </div>,
    },
  ]
  return <>
    <PageHeader eyebrow="Saved experiment evidence" title="Experiments lab" description="Comparisons and charts below use the repository's saved experiment outputs; no experiments are rerun by this page." />
    <PageTabs label="Experiments evidence" tabs={tabs} />
  </>
}

function robustnessLabel(row) {
  const level = Number(row.level)
  const percent = `${(level * 100).toFixed(0)}%`
  if (row.experiment === 'clean') return 'Clean validation'
  if (row.experiment === 'missing_values') return `Missing values · ${percent} of cells`
  if (row.experiment === 'numerical_noise') return `Gaussian noise · ${percent} of feature SD`
  if (row.experiment === 'reduced_usage') return 'Usage reduced · seconds and calls × 0.75'
  if (row.experiment === 'reduced_sms') return 'SMS reduced · frequency × 0.50'
  if (row.experiment === 'complaint_increase') return 'Complaint increase · all set to 1'
  if (row.experiment === 'combined_shift') return 'Combined usage × 0.75 and SMS × 0.50'
  return row.experiment.replaceAll('_', ' ')
}

function robustnessChartLabel(row) {
  const level = Number(row.level)
  const percent = `${(level * 100).toFixed(0)}%`
  if (row.experiment === 'clean') return 'Clean'
  if (row.experiment === 'missing_values') return `Missing ${percent}`
  if (row.experiment === 'numerical_noise') return `Noise ${percent} SD`
  if (row.experiment === 'reduced_usage') return 'Usage × 0.75'
  if (row.experiment === 'reduced_sms') return 'SMS × 0.50'
  if (row.experiment === 'complaint_increase') return 'Complaints = 1'
  if (row.experiment === 'combined_shift') return 'Combined shift'
  return row.experiment.replaceAll('_', ' ')
}

function groupLabel(row) {
  if (row.subgroup === 'complains') return Number(row.value) ? 'Complaint' : 'No complaint'
  if (row.subgroup === 'tariff_plan') return Number(row.value) === 1 ? 'Pay-as-you-go' : 'Contract'
  const name = row.subgroup === 'charge_amount' ? 'Charge band' : 'Age group'
  return `${name} ${row.value}`
}

function Robustness() {
  const robustness = useApi('/api/experiments/robustness')
  const runs = useApi('/api/experiments/robustness-runs')
  const calibration = useApi('/api/experiments/calibration')
  const importance = useApi('/api/experiments/feature-importance')
  const errorAnalysis = useApi('/api/experiments/error-analysis')
  const [subgroupFeature, setSubgroupFeature] = useState('charge_amount')
  const all = [robustness, runs, calibration, importance, errorAnalysis]
  const loading = all.some((item) => item.loading)
  const error = all.find((item) => item.error)?.error
  if (loading || error) return <LoadState loading={loading} error={error} loadingText="Loading robustness and explainability evidence…" />
  const runRows = runs.data || []
  const grouped = (robustness.data || []).map((row) => {
    const selected = runRows.filter((item) => item.experiment === row.experiment && Number(item.level) === Number(row.level))
    const evaluatedRecords = selected.reduce((sum, item) => sum + Number(item.tn) + Number(item.fp) + Number(item.fn) + Number(item.tp), 0)
    const runCost = selected.reduce((sum, item) => sum + Number(item.total_cost), 0)
    const folds = new Set(selected.map((item) => item.fold)).size
    const repetitions = new Set(selected.map((item) => item.repetition)).size
    return {
      ...row,
      display: robustnessLabel(row),
      chart_display: robustnessChartLabel(row),
      run_count: selected.length,
      fold_count: folds,
      perturbation_repetitions: repetitions,
      evaluated_records: evaluatedRecords,
      cost_per_evaluation: evaluatedRecords ? runCost / evaluatedRecords : null,
    }
  })
  const brier = calibration.data?.[0]
  const features = importance.data || []
  const subgroupRows = (errorAnalysis.data || []).filter((row) => row.subgroup === subgroupFeature)
  const subgroupValue = (row) => {
    const positiveSupport = Number(row.positive_support)
    const truePositives = positiveSupport - Number(row.fn)
    const predictedPositives = truePositives + Number(row.fp)
    return { positiveSupport, truePositives, predictedPositives }
  }
  const subgroupMetric = (key, row) => {
    const support = subgroupValue(row)
    if (key === 'recall' && support.positiveSupport === 0) return 'Undefined · no churn support'
    if (key === 'precision' && support.predictedPositives === 0) return 'Undefined · no predicted churn'
    if (key === 'f1' && support.positiveSupport === 0 && support.predictedPositives === 0) return 'Undefined · no positive class'
    return Number(row[key]).toFixed(3)
  }
  const tabs = [
    {
      id: 'stress',
      label: 'Stress tests',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Validation stress tests" title="Perturbation sensitivity" description="Only saved validation-fold experiments are shown. Shift conditions are synthetic and do not estimate performance under a measured production distribution." />
        <div className="grid-two">
          <ChartCard title="Mean validation F1 by condition" description="F1 is the saved mean across validation folds." height={400}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={grouped} layout="vertical" margin={{ top: 8, right: 20, bottom: 8, left: 140 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" domain={[0, 1]} />
                <YAxis type="category" dataKey="chart_display" width={135} tick={{ fontSize: 12 }} />
                <Tooltip labelFormatter={(label) => grouped.find((row) => row.chart_display === label)?.display || label} formatter={(value) => [Number(value).toFixed(3), 'Mean validation F1']} />
                <Bar dataKey="f1" name="Mean validation F1" fill={CHART_COLORS.teal} radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </ChartCard>
          <ChartCard title="Hypothetical cost per scored prediction" description="Aggregated run cost divided by the summed confusion-matrix denominator across repetitions and folds." height={400}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={grouped} layout="vertical" margin={{ top: 8, right: 22, bottom: 8, left: 140 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tickFormatter={(value) => `${Number(value).toFixed(1)} NIS`} />
                <YAxis type="category" dataKey="chart_display" width={135} tick={{ fontSize: 12 }} />
                <Tooltip labelFormatter={(label) => grouped.find((row) => row.chart_display === label)?.display || label} formatter={(value) => [`${Number(value).toFixed(3)} NIS`, 'Per scored prediction']} />
                <Bar dataKey="cost_per_evaluation" name="Cost per scored prediction" fill={CHART_COLORS.orange} radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </ChartCard>
        </div>
        <div className="notice">Missingness masks the listed percentage of feature cells. Gaussian noise uses the listed fraction of each feature's standard deviation, is clipped to documented bounds, and rounded back to integer values. Missingness and noise use three repetitions per fold; each one-off synthetic shift uses one repetition per fold.</div>
        <TableCard title="Stress-test evidence · raw sums and normalized cost">
          <DataTable rows={grouped} columns={[
            { key: 'display', label: 'Experiment / perturbation' }, { key: 'fold_count', label: 'Validation folds' },
            { key: 'perturbation_repetitions', label: 'Repetitions per fold' }, { key: 'run_count', label: 'Saved fold-runs' },
            { key: 'evaluated_records', label: 'Predictions scored' }, { key: 'f1', label: 'Mean validation F1' },
            { key: 'recall', label: 'Mean validation recall' }, { key: 'fp', label: 'Aggregated FP' },
            { key: 'fn', label: 'Aggregated FN' }, { key: 'total_cost', label: 'Aggregated cost (NIS)' },
            { key: 'cost_per_evaluation', label: 'Cost per scored prediction (NIS)', digits: 3 },
          ]} rowKey={(row) => `${row.experiment}-${row.level}`} />
        </TableCard>
        <p className="subtle-note">Aggregated cost spans all saved fold-runs; repeated perturbation evaluations increase the denominator. The normalized value is per scored prediction, not per unique customer. Cost assumptions remain FP = 20 NIS and FN = 200 NIS.</p>
      </div>,
    },
    {
      id: 'errors',
      label: 'Error analysis',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Group-aware OOF validation" title="Subgroup error diagnostics" description="Subgroups are filtered from saved out-of-fold validation evidence. Exact class support is counted from the 2,279-row training partition; holdout records are not involved." />
        <div className="filter-bar">
          <label htmlFor="subgroup-feature">Subgroup feature
            <select id="subgroup-feature" value={subgroupFeature} onChange={(event) => setSubgroupFeature(event.target.value)}>
              {[...new Set((errorAnalysis.data || []).map((row) => row.subgroup))].map((feature) => <option key={feature} value={feature}>{formatColumn(feature)}</option>)}
            </select>
          </label>
          <span>{subgroupRows.length} saved groups · values use training-only records</span>
        </div>
        <TableCard title={`${formatColumn(subgroupFeature)} groups · OOF validation`}>
          <DataTable rows={subgroupRows.map((row) => ({ ...row, display_value: groupLabel(row) }))} columns={[
            { key: 'display_value', label: 'Group value' }, { key: 'rows', label: 'Sample size' },
            { key: 'positive_support', label: 'Churn support' }, { key: 'negative_support', label: 'Non-churn support' },
            { key: 'accuracy' }, { key: 'precision', render: (value, row) => subgroupMetric('precision', row) },
            { key: 'recall', render: (value, row) => subgroupMetric('recall', row) },
            { key: 'f1', render: (value, row) => subgroupMetric('f1', row) }, { key: 'fp' }, { key: 'fn' },
            { key: 'total_cost', label: 'Hypothetical cost (NIS)' },
          ]} rowKey={(row) => `${row.subgroup}-${row.value}`} />
        </TableCard>
        <div className="notice">The source evaluation maps undefined precision/F1 cases to zero. Rows with zero verified churn support show recall as undefined rather than implying successful detection; precision is also marked undefined when no churn prediction was made. Sparse groups are descriptive, not fairness guarantees.</div>
      </div>,
    },
    {
      id: 'importance',
      label: 'Feature importance',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Validation permutation evidence" title="Permutation importance" description="Saved mean change in validation score with its standard deviation. Importance describes predictive association, not causal influence or a customer-level explanation." />
        <ChartCard title="Mean importance ± one saved standard deviation" description="Original feature names are preserved; uncertainty bars show the saved importance standard deviation." height={430}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={features} layout="vertical" margin={{ top: 8, right: 28, bottom: 8, left: 205 }}>
              <CartesianGrid strokeDasharray="3 3" horizontal={false} />
              <XAxis type="number" label={{ value: 'Mean permutation importance', position: 'insideBottom', offset: -3 }} />
              <YAxis type="category" dataKey="feature" width={200} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(value, name) => [Number(value).toFixed(4), name]} />
              <Bar dataKey="importance_mean" name="Mean importance" fill={CHART_COLORS.teal} radius={[0, 4, 4, 0]}>
                <ErrorBar dataKey="importance_std" direction="x" width={5} stroke={CHART_COLORS.navy} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
        <TableCard title="Saved feature importance and variability">
          <DataTable rows={features} columns={[
            { key: 'feature', label: 'Original feature name' }, { key: 'importance_mean', label: 'Mean importance' },
            { key: 'importance_std', label: 'Importance SD' },
          ]} rowKey={(row) => row.feature} />
        </TableCard>
      </div>,
    },
    {
      id: 'calibration',
      label: 'Calibration',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Out-of-fold validation" title="Calibration decision" description="The saved fold-contained sigmoid candidate did not improve Brier score, so the frozen pipeline retains uncalibrated model scores." />
        <ChartCard title="Brier score comparison · lower is better" description="Saved validation evidence; these scores are not probabilities for individual customers." height={290}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={[
              { candidate: 'Uncalibrated', brier: brier.uncalibrated_brier },
              { candidate: 'Sigmoid calibrated', brier: brier.calibrated_brier },
            ]} margin={{ top: 10, right: 18, bottom: 10, left: 12 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="candidate" />
              <YAxis domain={[0, 'auto']} />
              <Tooltip formatter={(value) => [Number(value).toFixed(5), 'Brier score']} />
              <Bar dataKey="brier" name="Brier score" radius={[4, 4, 0, 0]}>
                <Cell fill={CHART_COLORS.teal} /><Cell fill={CHART_COLORS.orange} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
        <div className="kpi-grid two">
          <MetricCard label="Uncalibrated Brier score" value={brier.uncalibrated_brier.toFixed(5)} detail="Lower validation Brier score" tone="teal" icon={CheckCircle2} />
          <MetricCard label="Sigmoid-calibrated Brier score" value={brier.calibrated_brier.toFixed(5)} detail="Higher score; calibration not retained" icon={Activity} />
        </div>
        <div className="notice">The uncalibrated candidate was retained because its saved validation Brier score was lower (0.03980 vs 0.04344). The application presents model risk scores on a 0–1 scale, not reliable probabilities.</div>
      </div>,
    },
  ]
  return <>
    <PageHeader eyebrow="Validation stress tests" title="Robustness & explainability" description="Saved validation-only stress tests, subgroup diagnostics, calibration, and feature-importance evidence." />
    <PageTabs label="Robustness and explainability evidence" tabs={tabs} />
  </>
}

function Dataset() {
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(10)
  const summary = useApi('/api/dataset/summary')
  const features = useApi('/api/dataset/features')
  const eda = useApi('/api/dataset/eda')
  const preview = useApi(`/api/dataset/preview?page=${page}&size=${pageSize}`)
  const loading = summary.loading || features.loading || eda.loading
  const error = summary.error || features.error || eda.error
  if (loading || error) return <LoadState loading={loading} error={error} loadingText="Loading training-data metadata…" />
  const previewData = preview.data
  const pageCount = Math.max(1, Math.ceil((previewData?.total || 0) / (previewData?.size || pageSize)))
  const rows = (previewData?.rows || []).map((row) => ({ ...row }))
  const columns = Object.keys(rows[0] || {}).map((key) => ({
    key,
    label: key === 'churn' ? 'Churn · target' : formatColumn(key),
    render: (value) => key === 'churn' ? (Number(value) ? '1 · Churn' : '0 · Non-churn') : value,
  }))
  const categoryLabel = (row) => {
    if (row.feature === 'complains') return Number(row.code) ? 'Complaint' : 'No complaint'
    if (row.feature === 'tariff_plan') return Number(row.code) === 1 ? 'Pay-as-you-go' : 'Contract'
    if (row.feature === 'status') return Number(row.code) === 1 ? 'Active' : 'Inactive'
    return `Code ${row.code}`
  }
  const tabs = [
    {
      id: 'overview',
      label: 'Data overview',
      content: <div className="tab-section">
        <div className="grid-two dataset-summary">
          <article className="card">
            <div className="card-heading"><h3>Dataset partitions</h3><span className="pill neutral">Fixed split</span></div>
            <dl className="config-list">
              <div><dt>Source</dt><dd>{summary.data.source}</dd></div>
              <div><dt>Original rows</dt><dd>{summary.data.original_records.toLocaleString()}</dd></div>
              <div><dt>Cleaned rows</dt><dd>{summary.data.cleaned_records.toLocaleString()}</dd></div>
              <div><dt>Exact duplicates removed</dt><dd>{summary.data.removed_duplicates.toLocaleString()}</dd></div>
              <div><dt>Development rows</dt><dd>{summary.data.training_records.toLocaleString()}</dd></div>
              <div><dt>Protected holdout</dt><dd>{summary.data.held_out_records.toLocaleString()} rows · records excluded</dd></div>
            </dl>
          </article>
          <article className="card">
            <div className="card-heading"><h3>Split and overlap interpretation</h3><span className="pill neutral">Seed {summary.data.random_state}</span></div>
            <p>The original {summary.data.split_method} split grouped the full original input profile through <code>group_id</code>; {summary.data.original_group_overlap_count} original groups were shared across train and holdout.</p>
            <p>Development folds then grouped identical approved ten-feature profiles. A later audit found {summary.data.reduced_feature_overlap_records} reduced-feature profile overlaps across the preserved original train/holdout boundary. These are feature-profile matches, not proof of customer identity.</p>
            <p>The full holdout remains primary. The three-record-excluded subset is supplementary sensitivity evidence only; no split was regenerated.</p>
          </article>
        </div>
        <div className="kpi-grid two dataset-class-kpis">
          <MetricCard label="Training class 0 · retained" value={Number(summary.data.class_distribution['0']).toLocaleString()} detail="Development partition only" icon={Users} />
          <MetricCard label="Training class 1 · churn" value={Number(summary.data.class_distribution['1']).toLocaleString()} detail="Target label; not a prediction input" tone="teal" icon={Target} />
        </div>
        <div className="notice">The training preview and EDA below use only processed/train.csv. Holdout rows and labels are never returned by dataset endpoints.</div>
      </div>,
    },
    {
      id: 'eda',
      label: 'Exploratory analysis',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Saved training-only evidence" title="Exploratory data analysis" description="Plots and tables are existing repository artifacts produced from the training partition; they are displayed as saved and are not regenerated by the application." />
        <div className="plot-grid">
          <PlotCard title="Training class distribution" plot="training-class-distribution" alt="Saved class distribution plot using the training partition only" description="Training partition · target class counts." />
          <PlotCard title="Training feature distributions" plot="training-distributions" alt="Saved feature distribution plots using the training partition only" description="Training partition · observed feature distributions." />
          <PlotCard title="Training category churn rates" plot="training-category-rates" alt="Saved categorical churn rate plots using training data only" description="Training partition · categorical rates." />
          <PlotCard title="Training class comparisons" plot="training-class-boxes" alt="Saved feature box plots by training target class" description="Training partition · feature distributions by target class." />
          <PlotCard title="Training feature correlations" plot="training-correlations" alt="Saved feature correlation heatmap using training data only" description="Training partition · correlations are descriptive, not causal." />
        </div>
        <TableCard title="Saved categorical rates · training partition" description="The mean is the observed churn (class 1) share within each category. Counts and rates are descriptive.">
          <DataTable rows={eda.data.categories} columns={[
            { key: 'feature', label: 'Feature', render: (value) => formatColumn(value) },
            { key: 'code', label: 'Category', render: (value, row) => categoryLabel({ ...row, code: value }) },
            { key: 'size', label: 'Training records' }, { key: 'sum', label: 'Churn records' },
            { key: 'mean', label: 'Observed churn share', render: (value) => `${(Number(value) * 100).toFixed(1)}%` },
          ]} rowKey={(row) => `${row.feature}-${row.code}`} />
        </TableCard>
        <p className="subtle-note">EDA uses training rows only. Distributions and associations describe this sample; they do not establish causal relationships or represent the protected holdout.</p>
      </div>,
    },
    {
      id: 'dictionary',
      label: 'Feature dictionary',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Approved model inputs" title="Feature dictionary" description="Technical CSV field names remain visible alongside human-readable labels. Observed ranges are from the training sample and are not hard validity limits." />
        <TableCard title={`Ten approved inputs · ${features.data.length} unique fields`}>
          <DataTable rows={features.data} columns={[
            { key: 'name', id: 'display-label', label: 'Display label', render: (value) => formatColumn(value) },
            { key: 'name', id: 'csv-field', label: 'CSV field name', render: (value) => <code>{value}</code> },
            { key: 'data_type', label: 'Data type' }, { key: 'units', label: 'Meaning / units' },
            { key: 'observed_range', label: 'Observed training range' }, { key: 'description', label: 'Description' },
          ]} rowKey={(row) => row.name} />
        </TableCard>
        <article className="card target-definition">
          <span className="eyebrow">Outcome · excluded from model inputs</span>
          <h3>Target variable: churn</h3>
          <p>Class 0 means retained and class 1 means churned at month 12. It is shown only in the training preview, never included among the ten prediction inputs, and is not exposed for individual holdout records.</p>
        </article>
      </div>,
    },
    {
      id: 'preview',
      label: 'Training preview',
      content: <div className="tab-section">
        <SectionHeading eyebrow="Training data only" title="Paginated training preview" description="The endpoint returns processed/train.csv rows only. No protected holdout records or labels are included." />
        {preview.loading || preview.error
          ? <LoadState loading={preview.loading} error={preview.error} loadingText="Loading training page…" />
          : <TableCard title={`Training preview · page ${previewData.page} of ${pageCount}`} description={`Showing ${rows.length} of ${previewData.total.toLocaleString()} training rows. Target is visible for training examples only.`} className="preview-card">
            <div className="table-toolbar">
              <label htmlFor="preview-page-size">Rows per page
                <select id="preview-page-size" value={pageSize} onChange={(event) => { setPage(1); setPageSize(Number(event.target.value)) }}>
                  {[10, 25, 50].map((size) => <option key={size} value={size}>{size}</option>)}
                </select>
              </label>
              <span>Holdout excluded: {previewData.holdout_excluded ? 'yes' : 'unknown'}</span>
            </div>
            <DataTable rows={rows} columns={columns} emptyMessage="No training rows are available for this page." />
            <div className="pagination">
              <button className="button secondary" type="button" onClick={() => setPage(1)} disabled={page === 1}>First</button>
              <button className="button secondary" type="button" onClick={() => setPage((value) => Math.max(1, value - 1))} disabled={page === 1}>Previous</button>
              <span aria-live="polite">Page {page} / {pageCount}</span>
              <button className="button secondary" type="button" onClick={() => setPage((value) => Math.min(pageCount, value + 1))} disabled={page >= pageCount}>Next</button>
              <button className="button secondary" type="button" onClick={() => setPage(pageCount)} disabled={page >= pageCount}>Last</button>
            </div>
          </TableCard>}
      </div>,
    },
  ]
  return <>
    <PageHeader eyebrow="Training data only" title="Dataset explorer" description="Explore documented features and paginated training examples. The protected holdout rows and labels are never returned by this page." />
    <div className="dataset-notice"><Database size={20} /><div><strong>Outcome: churn</strong><p>Class 0 = retained; class 1 = churned at month 12. This target is not one of the ten model inputs.</p></div></div>
    <PageTabs label="Dataset explorer sections" tabs={tabs} />
  </>
}

const workflow = [
  ['Data collection', 'UCI Iranian Churn observations and documented field definitions.'],
  ['Cleaning', 'Training-data checks; remove exact duplicate full records before the fixed split.'],
  ['Original fixed split', 'Preserve the StratifiedGroupKFold split using original group_id metadata.'],
  ['Development folds', 'Create five group-aware folds from identical ten-input profiles.'],
  ['Fold-local preprocessing', 'Fit learned transformations only within each training fold.'],
  ['Model training', 'Compare six classifiers and controlled feature/scaling configurations.'],
  ['Validation', 'Use group-aware and nested estimates for selection, calibration, and threshold analysis.'],
  ['Final evaluation', 'Evaluate the frozen model on the fixed holdout; publish aggregate metrics only.'],
  ['Prediction', 'Apply ten approved inputs to the frozen pipeline and threshold.'],
]

function About() {
  return <>
    <PageHeader eyebrow="Method and governance" title="About & methodology" description="How the project moves from source data to decision support, with limitations and authorization clearly stated." />
    <article className="card problem-statement">
      <span className="eyebrow">Project objective</span>
      <h3>Support proportionate, human-reviewed retention outreach</h3>
      <p>ChurnGuard compares binary classifiers that identify customers at risk of month-12 churn from historical usage and subscription signals. The prototype supports prioritization; it does not confirm an individual outcome or automate customer treatment.</p>
    </article>
    <section className="section-block">
      <SectionHeading eyebrow="End-to-end method" title="Workflow" description="The fixed holdout is reserved for the final independent evaluation; model development decisions use training and validation data." />
      <ol className="workflow">{workflow.map(([title, detail], index) => <li key={title}><span className="workflow-step">{String(index + 1).padStart(2, '0')}</span><div><strong>{title}</strong><p>{detail}</p></div></li>)}</ol>
    </section>
    <div className="grid-two methodology-grid">
      <article className="card"><span className="eyebrow">Split design</span><h3>Original split and development folds</h3><p>The preserved original split grouped identical full input tuples through group_id. Model-development folds separately grouped identical profiles of the approved ten inputs. These are different grouping stages and should not be conflated.</p></article>
      <article className="card"><span className="eyebrow">Overlap limitation</span><h3>Reduced-feature profile overlap</h3><p>Three identical reduced-feature profiles overlap between training and the original fixed holdout. The split was preserved. Full holdout remains primary; the 568-record profile-excluded analysis is supplementary. This is a profile match, not proof of customer identity.</p></article>
      <article className="card"><span className="eyebrow">Model selection</span><h3>Frozen Random Forest</h3><p>Random Forest was selected on group-aware validation evidence. Its 0.215 threshold was selected on validation cost, not holdout results. Nested validation is reported separately as a more independent development estimate.</p></article>
      <article className="card"><span className="eyebrow">Score interpretation</span><h3>Uncalibrated model score</h3><p>Calibration did not improve the saved validation Brier score. Scores are not reliable probabilities or causal explanations and should not be used as the sole basis for customer treatment.</p></article>
      <article className="card"><span className="eyebrow">Cost assumptions</span><h3>Hypothetical business analysis</h3><p>FP = 20 NIS and FN = 200 NIS are academic assumptions, not validated operational costs. The threshold simulator uses validation predictions and does not change the frozen decision threshold.</p></article>
      <article className="card"><span className="eyebrow">Responsible use</span><h3>Human review and ethics</h3><p>Dataset limitations, subgroup differences, potential operational bias, and false intervention costs require human review. Predictions are decision support, not confirmed future outcomes.</p></article>
      <article className="card"><span className="eyebrow">AI disclosure</span><h3>AI assistance</h3><p>AI assistance was used to inspect and implement project artifacts. Student contributions and understanding must be disclosed and verified by the students; no individual contribution is inferred here.</p></article>
      <article className="card"><span className="eyebrow">Application stack</span><h3>Reproducible technology choices</h3><p>React 19 with Vite and Recharts for the interface; Flask for the JSON API; pandas and scikit-learn for saved evidence and model serving; NumPy for the from-scratch KNN verification.</p></article>
    </div>
    <div className="notice">The final holdout evaluation was authorized by the student under the documented fixed-split protocol. No instructor approval is claimed.</div>
  </>
}

function App() {
  return <BrowserRouter><Layout><Routes>
    <Route path="/" element={<Overview />} />
    <Route path="/predict" element={<Prediction />} />
    <Route path="/performance" element={<Performance />} />
    <Route path="/experiments" element={<Experiments />} />
    <Route path="/decision" element={<Decision />} />
    <Route path="/robustness" element={<Robustness />} />
    <Route path="/dataset" element={<Dataset />} />
    <Route path="/about" element={<About />} />
  </Routes></Layout></BrowserRouter>
}

export default App
