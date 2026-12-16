import { useEffect, useState } from 'react'
import { BrowserRouter, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import axios from 'axios'
import {
  BarChart3, ChevronLeft, ChevronRight, CircleHelp, Database,
  FlaskConical, Gauge, LayoutDashboard, Menu, ShieldCheck,
  Target, Users, X,
} from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, Legend,
  Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import './App.css'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || 'http://127.0.0.1:5000',
  timeout: 10000,
})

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

function Layout({ children }) {
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()
  const current = nav.find((item) => item[1] === location.pathname)?.[0] || 'ChurnGuard'
  return (
    <div className="app-shell">
      <aside className={`sidebar ${collapsed ? 'collapsed' : ''} ${mobileOpen ? 'mobile-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark">CG</div>
          {!collapsed && <div><strong>ChurnGuard</strong><span>Predict. Understand. Retain.</span></div>}
        </div>
        <button className="collapse" onClick={() => setCollapsed(!collapsed)} aria-label="Toggle sidebar">
          {collapsed ? <ChevronRight size={18} /> : <ChevronLeft size={18} />}
        </button>
        <nav>
          {nav.map(([label, path, Icon]) => (
            <NavLink key={path} to={path} onClick={() => setMobileOpen(false)}
              className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`} title={collapsed ? label : undefined}>
              <Icon size={19} /><span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <button className="mobile-close" onClick={() => setMobileOpen(false)} aria-label="Close menu"><X /></button>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <button className="menu-button" onClick={() => setMobileOpen(true)} aria-label="Open menu"><Menu /></button>
          <div><div className="breadcrumb">Analytics / {current}</div><h1>{current}</h1></div>
          <div className="status"><span />Model: Student-authorized holdout complete</div>
        </header>
        <main>{children}</main>
        <footer>
          <span>ChurnGuard · Academic decision-support prototype</span>
          <span>Validation complete · Holdout student-authorized</span>
        </footer>
      </div>
    </div>
  )
}

function PageHeader({ title, description }) {
  return <div className="page-header"><div><h2>{title}</h2><p>{description}</p></div></div>
}

function MetricCard({ label, value, detail, tone }) {
  return <article className="metric-card"><div className="metric-label">{label}</div><div className={`metric-value ${tone || ''}`}>{value}</div><div className="metric-detail">{detail}</div></article>
}

function ChartCard({ title, children, wide }) {
  return <article className={`card chart-card ${wide ? 'wide' : ''}`}><h3>{title}</h3><div className="chart-wrap">{children}</div></article>
}

function useApi(path) {
  const [response, setResponse] = useState({ path: null, data: null, error: '' })
  useEffect(() => {
    let active = true
    const controller = new AbortController()
    api.get(path, { signal: controller.signal })
      .then((res) => {
        if (active) setResponse({ path, data: res.data, error: '' })
      })
      .catch((err) => {
        if (active && !controller.signal.aborted) {
          setResponse({ path, data: null, error: err.response?.data?.detail || err.message })
        }
      })
    return () => {
      active = false
      controller.abort()
    }
  }, [path])
  const current = response.path === path
  return {
    data: current ? response.data : null,
    loading: !current,
    error: current ? response.error : '',
  }
}

function Overview() {
  const { data, loading, error } = useApi('/api/overview')
  if (loading) return <div className="loading">Loading dashboard...</div>
  if (error) return <div className="error-state">{error}</div>
  const distribution = [
    { name: 'Retained', value: data.class_distribution.retained },
    { name: 'Churn', value: data.class_distribution.churn },
  ]
  return (
    <>
      <PageHeader title="Executive Overview" description="Training and validation evidence for the customer churn decision-support system." />
      <div className="kpi-grid">
        <MetricCard label="Original dataset" value={data.original_records.toLocaleString()} detail="3,150 source records" />
        <MetricCard label="Cleaned dataset" value={data.cleaned_records.toLocaleString()} detail="300 duplicates removed" />
        <MetricCard label="Training records" value={data.training_records.toLocaleString()} detail="Fixed development partition" />
        <MetricCard label="Approved features" value={data.approved_features} detail="Ten predictive inputs" />
      </div>
      <div className="kpi-grid">
        <MetricCard label="Evaluated classifiers" value={data.evaluated_classifiers} detail="Six tuned candidate families" />
        <MetricCard label="Selected model" value={data.selected_model || 'Unavailable'} detail="Chosen from validation evidence" tone="teal" />
        <MetricCard label="Validation F1" value={data.validation_f1?.toFixed(3)} detail="Out-of-fold result" tone="teal" />
        <MetricCard label="Validation recall" value={data.validation_recall?.toFixed(3)} detail="Churn class 1" tone="teal" />
      </div>
      <div className="grid-two">
        <ChartCard title="Churn class distribution">
          <ResponsiveContainer width="100%" height={260}>
            <PieChart><Pie data={distribution} dataKey="value" nameKey="name" innerRadius={62} outerRadius={92} fill="#0F766E">
              {distribution.map((_, i) => <Pie key={i} />)}
            </Pie><Tooltip /></PieChart>
          </ResponsiveContainer>
        </ChartCard>
        <ChartCard title="Selected model summary">
          <div className="summary-block">
            <div><span>Model</span><strong>{data.selected_model}</strong></div>
            <div><span>Validation F1</span><strong>{data.validation_f1?.toFixed(4)}</strong></div>
            <div><span>Validation recall</span><strong>{data.validation_recall?.toFixed(4)}</strong></div>
            <div><span>Hypothetical cost</span><strong>{data.validation_business_cost?.toLocaleString()} NIS</strong></div>
            <div><span>Cost threshold</span><strong>{data.validation_business_threshold?.toFixed(3)}</strong></div>
          </div>
          <a className="primary-link" href="/predict">Assess a customer</a>
        </ChartCard>
      </div>
      <div className="notice"><strong>Holdout evaluated.</strong> Student-authorized final results are available. This does not claim instructor approval.</div>
    </>
  )
}

const defaults = {
  call_failure: 2, subscription_length: 24, seconds_of_use: 5000,
  frequency_of_use: 60, frequency_of_sms: 20, distinct_called_numbers: 25,
  charge_amount: 2, age_group: 3, complains: 0, tariff_plan: 1,
}

function Prediction() {
  const [form, setForm] = useState(defaults)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const update = (key, value) => setForm((old) => ({ ...old, [key]: value === '' ? '' : Number(value) }))
  const submit = async (event) => {
    event.preventDefault()
    setLoading(true); setError(''); setResult(null)
    try { setResult((await api.post('/api/predict', form)).data) }
    catch (err) { setError(err.response?.data?.detail || err.message) }
    finally { setLoading(false) }
  }
  const fields = [
    ['call_failure', 'Call failures', '0-36'],
    ['subscription_length', 'Subscription length', 'Months, 3-47'],
    ['seconds_of_use', 'Seconds of use', '0-17090 seconds'],
    ['frequency_of_use', 'Frequency of use', '0-255 calls'],
    ['frequency_of_sms', 'Frequency of SMS', '0-522 messages'],
    ['distinct_called_numbers', 'Distinct called numbers', '0-97'],
    ['charge_amount', 'Charge amount', 'Charge band 0-10'],
    ['age_group', 'Age group', 'Age band 1-5'],
  ]
  return (
    <>
      <PageHeader title="Customer Assessment" description="Enter approved customer behavior fields for a model-based decision-support estimate." />
      <div className="prediction-grid">
        <form className="card prediction-form" onSubmit={submit}>
          <div className="form-section"><h3>Customer Profile</h3>
            <div className="form-grid">
              {fields.slice(6).map(([key, label, hint]) => <label key={key}>{label}<input type="number" value={form[key]} onChange={(e) => update(key, e.target.value)} /><span>{hint}</span></label>)}
              <label>Complaints<select value={form.complains} onChange={(e) => update('complains', e.target.value)}><option value={0}>No complaint</option><option value={1}>Complaint</option></select></label>
              <label>Tariff plan<select value={form.tariff_plan} onChange={(e) => update('tariff_plan', e.target.value)}><option value={1}>Pay-as-you-go</option><option value={2}>Contract</option></select></label>
            </div>
          </div>
          <div className="form-section"><h3>Usage Behavior</h3><div className="form-grid">{fields.map(([key, label, hint]) => <label key={key}>{label}<input type="number" value={form[key]} onChange={(e) => update(key, e.target.value)} /><span>{hint}</span></label>)}</div></div>
          <div className="form-actions"><button type="button" className="secondary" onClick={() => setForm(defaults)}>Reset</button><button className="primary" type="submit" disabled={loading}>{loading ? 'Analyzing...' : 'Predict churn risk'}</button></div>
          {error && <div className="error-state">{error}</div>}
        </form>
        <article className="card result-card">
          <h3>Assessment Result</h3>
          {!result && <div className="empty-state"><Users /><p>Complete the form to generate a result.</p></div>}
          {result && <>
            <div className={`risk-banner ${result.predicted_class ? 'danger' : 'success'}`}>{result.predicted_label}</div>
            <div className="risk-score"><strong>{(result.risk_score * 100).toFixed(1)}%</strong><span>Model risk score</span></div>
            <div className="progress"><div style={{ width: `${result.risk_score * 100}%` }} /></div>
            <div className="summary-block">
              <div><span>Selected model</span><strong>{result.model_name}</strong></div>
              <div><span>Frozen threshold</span><strong>{result.classification_threshold}</strong></div>
              <div><span>Score type</span><strong>Uncalibrated</strong></div>
            </div>
            <div className="recommendation"><strong>Suggested action</strong><p>{result.predicted_class ? 'Prioritize for a retention review; verify customer context and available offer policy.' : 'Continue standard monitoring and avoid unnecessary intervention.'}</p></div>
          </>}
        </article>
      </div>
    </>
  )
}

function Performance() {
  const { data, loading, error } = useApi('/api/model/comparison')
  const holdout = useApi('/api/model/holdout')
  if (loading) return <div className="loading">Loading validation results...</div>
  if (error) return <div className="error-state">{error}</div>
  return (
    <>
      <PageHeader title="Model Performance" description="Validation and final holdout results are shown separately. The 0.215 threshold remains frozen." />
      <ChartCard title="Validation F1 comparison" wide>
        <ResponsiveContainer width="100%" height={320}>
          <BarChart data={[...data].sort((a,b) => b.f1-a.f1)}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="model" /><YAxis domain={[0,1]} /><Tooltip /><Legend /><Bar dataKey="f1" name="F1" fill="#0F766E" /><Bar dataKey="recall" name="Recall" fill="#14B8A6" /></BarChart>
        </ResponsiveContainer>
      </ChartCard>
      <article className="card table-card"><h3>Tuned model comparison</h3><div className="table-scroll"><table><thead><tr>{['Model','Accuracy','Precision','Recall','F1','ROC-AUC','PR-AUC','Cost'].map((h)=><th key={h}>{h}</th>)}</tr></thead><tbody>{data.map((r)=><tr key={r.model}><td>{r.model}</td><td>{r.accuracy?.toFixed(3)}</td><td>{r.precision?.toFixed(3)}</td><td>{r.recall?.toFixed(3)}</td><td><strong>{r.f1?.toFixed(3)}</strong></td><td>{r.roc_auc?.toFixed(3)}</td><td>{r.average_precision?.toFixed(3)}</td><td>{r.total_cost} NIS</td></tr>)}</tbody></table></div></article>
      {holdout.loading ? <div className="loading">Loading holdout results...</div> : holdout.error ? null : (
        <article className="card table-card">
          <h3>Final holdout results</h3>
          <div className="table-scroll">
            <table>
              <thead><tr>{['Evaluation','Threshold','Records','Accuracy','Precision','Recall','F1','ROC-AUC','PR-AUC','Cost'].map(h => <th key={h}>{h}</th>)}</tr></thead>
              <tbody>{holdout.data.metrics.map((row) => (
                <tr key={`${row.evaluation}-${row.threshold}`}>
                  <td>{row.evaluation.replaceAll('_', ' ')}</td>
                  <td>{row.threshold.toFixed(3)}</td>
                  <td>{row.records}</td>
                  <td>{row.accuracy.toFixed(4)}</td>
                  <td>{row.precision.toFixed(4)}</td>
                  <td>{row.recall.toFixed(4)}</td>
                  <td>{row.f1.toFixed(4)}</td>
                  <td>{row.roc_auc.toFixed(4)}</td>
                  <td>{row.pr_auc.toFixed(4)}</td>
                  <td>{row.total_cost} NIS</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </article>
      )}
      <div className="notice">The 0.215 threshold remains frozen. Student-authorized holdout evaluation is complete; this is not a claim of instructor approval.</div>
    </>
  )
}

function Decision() {
  const [threshold, setThreshold] = useState(0.215)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    api.post('/api/threshold/simulate', { threshold }, { signal: controller.signal })
      .then((response) => {
        setResult(response.data)
        setError('')
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setError(err.response?.data?.detail || err.message)
        }
      })
    return () => controller.abort()
  }, [threshold])
  const currentResult = result?.threshold === threshold ? result : null
  return (
    <>
      <PageHeader title="Decision & Cost Analysis" description="Explore saved validation predictions. FP = 20 NIS; FN = 200 NIS." />
      <div className="grid-two">
        <article className="card"><h3>Threshold simulator</h3><label className="slider-label">Decision threshold <strong>{threshold.toFixed(3)}</strong></label><input className="slider" type="range" min="0.05" max="0.95" step="0.005" value={threshold} onChange={(e) => { setError(''); setThreshold(Number(e.target.value)) }} />
          {currentResult && <div className="kpi-grid small"><MetricCard label="Precision" value={currentResult.precision.toFixed(3)} /><MetricCard label="Recall" value={currentResult.recall.toFixed(3)} /><MetricCard label="F1" value={currentResult.f1.toFixed(3)} /><MetricCard label="Cost" value={`${currentResult.total_cost} NIS`} /></div>}
          {error && <div className="error-state">{error}</div>}
        </article>
        <ChartCard title="Costs are hypothetical academic assumptions">
          {currentResult && <div className="summary-block"><div><span>False positives</span><strong>{currentResult.fp}</strong></div><div><span>False negatives</span><strong>{currentResult.fn}</strong></div><div><span>Cost per customer</span><strong>{currentResult.cost_per_customer.toFixed(2)} NIS</strong></div><div><span>Frozen threshold</span><strong>0.215</strong></div></div>}
        </ChartCard>
      </div>
    </>
  )
}

function Experiments() {
  const tuning = useApi('/api/experiments/tuning')
  const scaling = useApi('/api/experiments/scaling')
  const selection = useApi('/api/experiments/feature-selection')
  return (
    <>
      <PageHeader title="Experiments Lab" description="Real experiment outputs retained by the project." />
      <div className="grid-two">
        <ChartCard title="Scaling experiment"><ExperimentTable data={scaling.data} loading={scaling.loading} /></ChartCard>
        <ChartCard title="Feature selection experiment"><ExperimentTable data={selection.data} loading={selection.loading} /></ChartCard>
      </div>
      <article className="card table-card"><h3>Hyperparameter tuning trials</h3>{tuning.loading ? <div className="loading">Loading...</div> : <p>{tuning.data?.length ? `${tuning.data.length} recorded configurations across six candidate families.` : 'No trial file available.'}</p>}</article>
      <div className="grid-two">
        <article className="card"><h3>KNN from scratch</h3><p>Student 1 verified the NumPy implementation against scikit-learn: 93.9008% pooled accuracy and 100% decision agreement on the KNN baseline configuration.</p></article>
        <article className="card"><h3>Underfitting and overfitting</h3><p>Complexity evidence is derived from the controlled tuning trials and saved validation outputs. The final student defense should interpret fold means and variance rather than single holdout values.</p></article>
      </div>
    </>
  )
}

function ExperimentTable({ data, loading }) {
  if (loading) return <div className="loading">Loading...</div>
  if (!data) return <div className="empty-state">No result file.</div>
  let normalized = data
  if (typeof normalized === 'string') {
    try { normalized = JSON.parse(normalized) } catch { normalized = [] }
  }
  const rows = Array.isArray(normalized)
    ? normalized
    : (Array.isArray(normalized?.rows)
      ? normalized.rows
      : (Array.isArray(normalized?.value) ? normalized.value : Object.values(normalized || {})))
  const keys = Object.keys(rows[0] || {}).slice(0, 6)
  return <div className="table-scroll"><table><thead><tr>{keys.map(k => <th key={k}>{k}</th>)}</tr></thead><tbody>{rows.slice(0, 12).map((row,i)=><tr key={i}>{keys.map(k => <td key={k}>{typeof row[k] === 'number' ? row[k].toFixed(3) : String(row[k] ?? '')}</td>)}</tr>)}</tbody></table></div>
}

function SimplePage({ title, description, items }) {
  return <><PageHeader title={title} description={description} /><div className="grid-two">{items.map(([heading, text]) => <article className="card" key={heading}><h3>{heading}</h3><p>{text}</p></article>)}</div></>
}

function Robustness() {
  const robustness = useApi('/api/experiments/robustness')
  const calibration = useApi('/api/experiments/calibration')
  const importance = useApi('/api/experiments/feature-importance')
  const error = useApi('/api/experiments/error-analysis')
  const complexity = useApi('/api/experiments/complexity')
  return (
    <>
      <PageHeader title="Robustness & Explainability" description="Permitted validation-data stress tests and interpretability evidence." />
      <div className="grid-two">
        <ChartCard title="Robustness summary"><ExperimentTable data={robustness.data} loading={robustness.loading} /></ChartCard>
        <ChartCard title="Calibration summary"><ExperimentTable data={calibration.data} loading={calibration.loading} /></ChartCard>
      </div>
      <div className="grid-two">
        <ChartCard title="Permutation importance"><ExperimentTable data={importance.data} loading={importance.loading} /></ChartCard>
        <ChartCard title="Error by subgroup"><ExperimentTable data={error.data} loading={error.loading} /></ChartCard>
      </div>
      <ChartCard title="Model complexity evidence" wide><ExperimentTable data={complexity.data} loading={complexity.loading} /></ChartCard>
      <div className="notice">Robustness shifts are synthetic stress tests, not observed deployment shifts. Permutation importance indicates predictive association, not causation.</div>
    </>
  )
}

function Dataset() {
  const [page, setPage] = useState(1)
  const [features, setFeatures] = useState([])
  const [preview, setPreview] = useState(null)
  const [featureError, setFeatureError] = useState('')
  const [previewError, setPreviewError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    api.get('/api/dataset/features', { signal: controller.signal })
      .then((response) => setFeatures(response.data))
      .catch((error) => {
        if (!controller.signal.aborted) {
          setFeatureError(error.response?.data?.detail || error.message)
        }
      })
    return () => controller.abort()
  }, [])
  useEffect(() => {
    let active = true
    const controller = new AbortController()
    api.get('/api/dataset/preview', { params: { page, size: 10 }, signal: controller.signal })
      .then((response) => {
        if (active) {
          setPreview(response.data)
          setPreviewError('')
        }
      })
      .catch((error) => {
        if (active && !controller.signal.aborted) {
          setPreviewError(error.response?.data?.detail || error.message)
        }
      })
    return () => {
      active = false
      controller.abort()
    }
  }, [page])
  const loadPage = (next) => setPage(next)
  return <><PageHeader title="Dataset Explorer" description="Training-data metadata and permitted previews only. Holdout records and labels are excluded." />
    {featureError && <div className="error-state">{featureError}</div>}
    {previewError && <div className="error-state">{previewError}</div>}
    <div className="grid-two"><article className="card"><h3>Feature dictionary</h3><div className="feature-list">{features.map(f => <div key={f.name}><strong>{f.name}</strong><span>{f.description}</span></div>)}</div></article><article className="card"><h3>Dataset integrity</h3><div className="summary-block"><div><span>Source</span><strong>UCI Iranian Churn</strong></div><div><span>Cleaned rows</span><strong>2,850</strong></div><div><span>Training rows</span><strong>2,279</strong></div><div><span>Holdout rows</span><strong>571 protected</strong></div></div></article></div>
    {preview && <article className="card table-card"><h3>Training preview</h3><div className="table-scroll"><table><thead><tr>{Object.keys(preview.rows[0] || {}).map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{preview.rows.map((row,i)=><tr key={i}>{Object.keys(row).map(k=><td key={k}>{row[k]}</td>)}</tr>)}</tbody></table></div><div className="pagination"><button onClick={()=>loadPage(Math.max(1,page-1))} disabled={page===1}>Previous</button><span>Page {page}</span><button onClick={()=>loadPage(page+1)} disabled={page*10 >= preview.total}>Next</button></div></article>}
  </>
}

function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/predict" element={<Prediction />} />
          <Route path="/performance" element={<Performance />} />
          <Route path="/experiments" element={<Experiments />} />
          <Route path="/decision" element={<Decision />} />
          <Route path="/robustness" element={<Robustness />} />
          <Route path="/dataset" element={<Dataset />} />
          <Route path="/about" element={<SimplePage title="About & Methodology" description="Methodology, limitations and holdout policy." items={[
            ['Decision objective', 'Prioritize retention outreach by identifying customers likely to churn. A false negative costs 200 NIS and a false positive costs 20 NIS under hypothetical academic assumptions.'],
            ['Leakage prevention', 'The fixed train/test split is unchanged. Group-aware five-fold StratifiedGroupKFold uses identical ten-input profiles. Preprocessing fits inside each training fold.'],
            ['Model limitation', 'The displayed model score is not guaranteed as a calibrated probability. Predictions are decision-support estimates, not confirmed future outcomes.'],
            ['Holdout status', 'The 571-record fixed holdout was evaluated under explicit student authorization. Three ten-input overlap records were also excluded in a 568-record sensitivity analysis. No instructor approval claim is made.'],
            ['Ethics', 'Do not use predictions as sole decisions for customer treatment. Dataset limitations, operational bias and false intervention costs require human review.'],
            ['AI disclosure', 'AI assistance was used to inspect and implement project artifacts. Individual student work and understanding require separate verification and disclosure.'],
          ]} />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  )
}

export default App
