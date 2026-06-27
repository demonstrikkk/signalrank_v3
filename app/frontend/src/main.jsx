import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  AlertCircle,
  Bell,
  Boxes,
  Check,
  ChevronDown,
  Download,
  FileText,
  Gauge,
  Home,
  Inbox,
  LoaderCircle,
  Network,
  Play,
  Plus,
  Search,
  Settings2,
  ShieldCheck,
  Signal,
  Sparkles,
  UploadCloud,
  UserRound,
  Users,
} from 'lucide-react';
import './styles.css';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const navItems = [
  [Home, 'Home'],
  [Search, 'Search'],
  [Signal, 'Signals'],
  [Boxes, 'Roles'],
  [Inbox, 'Outreach'],
  [Gauge, 'Reports'],
  [Bell, 'Alerts'],
];

const workflow = ['Upload', 'Role DNA', 'Rank', 'Review', 'Export'];

const artifacts = [
  'submission.csv',
  'top100_full_review_pack.csv',
  'evidence_ledger.json',
  'recruiter_explanations.json',
  'evidence_graph.json',
  'calibration_report.json',
  'final_run_report.json',
];

const defaultCapabilities = {
  uploads: false,
  role_dna_compile: false,
  groq_assist: false,
  ranking: false,
  candidate_summary: false,
  candidate_compare: false,
  evidence_graph: false,
  calibration_upload: false,
  downloads: false,
  outreach: false,
  saved_views: false,
  notifications: false,
  candidate_profile_export: false,
};

async function api(path, options = {}) {
  const response = await fetch(`${API}${path}`, {
    headers: options.body instanceof FormData ? undefined : { 'Content-Type': 'application/json' },
    ...options,
  });
  const text = await response.text();
  const payload = text ? JSON.parse(text) : null;
  if (!response.ok) throw new Error(payload?.message || payload?.detail || response.statusText);
  return payload;
}

function fmt(value, digits = 2) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : '-';
}

function pct(value) {
  const number = Number(value || 0);
  return `${Math.round(number * 100)}%`;
}

function initials(label = '') {
  return String(label || '?').replace(/[^a-zA-Z0-9_ ]/g, '').split(/[_\s]+/).filter(Boolean).slice(-2).map(x => x[0]).join('').toUpperCase() || '?';
}

function scoreTone(score) {
  const n = Number(score || 0);
  if (n >= 0.85) return 'excellent';
  if (n >= 0.7) return 'strong';
  if (n >= 0.55) return 'review';
  return 'weak';
}

function Skeleton({ rows = 3 }) {
  return <div className="skeleton-stack">{Array.from({ length: rows }).map((_, i) => <span key={i} />)}</div>;
}

function Pill({ children, tone = 'neutral' }) {
  return <span className={`pill ${tone}`}>{children}</span>;
}

function MiniMetric({ label, value, hint }) {
  return <div className="mini-metric">
    <b>{value}</b>
    <span>{label}</span>
    {hint && <small>{hint}</small>}
  </div>;
}

function IconRail({ capabilities }) {
  return <aside className="icon-rail">
    <div className="rail-dots"><i /><i /><i /></div>
    <nav>{navItems.map(([Icon, label], index) => {
      const unsupported = label !== 'Roles';
      return <button key={label} className={index === 3 ? 'active' : ''} title={unsupported ? `${label} not available yet` : label} disabled={unsupported}>
        <Icon size={17} /><span>{label}</span>
      </button>;
    })}</nav>
    <div className="avatar">SR</div>
  </aside>;
}

function CommandBar({ run, createRun, query, setQuery, capabilities }) {
  return <header className="command-bar">
    <div className="logo-mark"><span /> SignalRank</div>
    <div className="role-head">
      <b>{run?.role_title || 'Recruiting intelligence run'}</b>
      <span>{run?.status || 'created'} / {run?.candidate_count || 0} candidates</span>
    </div>
    <label className="command-search"><Search size={16} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Filter shortlist by ID, evidence, verdict..." /></label>
    {capabilities.saved_views && <button className="soft-button">Saved views</button>}
    <button className="soft-button" onClick={createRun}><Plus size={15} /> New run</button>
    {capabilities.notifications && <button className="icon-button"><Bell size={16} /></button>}
    <button className="icon-button" title="Local session"><UserRound size={16} /></button>
  </header>;
}

function WorkflowStrip({ run, capabilities }) {
  const stage = run?.status === 'completed' ? 3 : run?.status === 'running' ? 2 : run?.status === 'dna_ready' ? 1 : run?.status === 'uploaded' ? 0 : 0;
  return <section className="workflow-strip">
    <div className="role-selector">
      <b>{run?.role_title || 'Current role'}</b>
      <span>{run?.candidate_count ? `${run.candidate_count} parsed candidates` : 'Candidate universe not uploaded'}</span>
    </div>
    {workflow.map((item, index) => <React.Fragment key={item}>
      <div className={`workflow-item ${index <= stage ? 'done' : ''} ${index === stage ? 'current' : ''}`}>
        <span>{index < stage ? <Check size={13} /> : index + 1}</span>
        <b>{item}</b>
        <small>{index === stage ? run?.stage || run?.status || 'ready' : index < stage ? 'Complete' : 'Queued'}</small>
      </div>
      {index < workflow.length - 1 && <i className={index < stage ? 'connector done' : 'connector'} />}
    </React.Fragment>)}
    {capabilities.downloads && run?.generated_files?.length > 0 && <a className="export-button" href={`${API}/api/runs/${run.run_id}/download-all`}><Download size={15} /> Export <ChevronDown size={14} /></a>}
  </section>;
}

function UniversePanel({ run, uploadCandidates, uploadProgress, setCandidateFile, candidateFile, uploadResult }) {
  const inputRef = useRef(null);
  return <section className="side-card universe">
    <div className="card-head"><span>Universe</span><small>Run workspace</small></div>
    <div className="universe-count"><b>{run?.candidate_count || uploadResult?.candidate_count || 0}</b><span>candidates</span></div>
    <p>{uploadResult?.sample_keys?.length ? `Sample fields: ${uploadResult.sample_keys.slice(0, 5).join(', ')}` : 'Upload a JSONL candidate universe to begin.'}</p>
    <button className="upload-target" onClick={() => inputRef.current?.click()}>
      <UploadCloud size={17} />
      <span>{candidateFile ? candidateFile.name : 'Upload candidate universe'}</span>
    </button>
    <input hidden ref={inputRef} type="file" accept=".jsonl" onChange={(event) => setCandidateFile(event.target.files?.[0] || null)} />
    <button className="line-button" disabled={!candidateFile || !run?.run_id} onClick={uploadCandidates}>Validate JSONL</button>
    <div className="thin-progress"><span style={{ width: `${uploadProgress || (run?.candidate_count ? 96 : 0)}%` }} /></div>
    <p>{uploadResult?.warnings?.join(' ') || (run?.candidate_count ? 'Candidate file parsed and ready.' : 'JSONL upload remains isolated inside this run.')}</p>
  </section>;
}

function RunProgressPanel({ run }) {
  const running = run?.status === 'running';
  const items = [
    ['created', 'Run created'],
    ['uploaded', 'Candidate universe parsed'],
    ['dna_ready', 'Role DNA compiled'],
    ['deep_scoring', 'Ranking stage: evidence scoring'],
    ['artifact_generation', 'Artifact generation'],
    ['completed', 'Ranking complete'],
  ];
  const done = new Set();
  if (run?.status) done.add(run.status);
  if (run?.stage) done.add(run.stage);
  if (run?.candidate_count) done.add('uploaded');
  if (['dna_ready', 'running', 'completed'].includes(run?.status)) done.add('dna_ready');
  if (run?.status === 'completed') items.forEach(([key]) => done.add(key));
  return <section className="side-card">
    <div className="card-head"><span>Run progress</span><small>{run?.status || 'not started'}</small></div>
    <div className="run-state">
      {running && <LoaderCircle className="spin" size={18} />}
      <b>{running ? 'Scoring candidates...' : run?.status === 'completed' ? 'Ranking complete' : 'Ready to rank'}</b>
      <span>{Math.round((run?.progress || 0) * 100)}%</span>
    </div>
    <div className="thin-progress black"><span style={{ width: `${Math.round((run?.progress || 0) * 100)}%` }} /></div>
    <ul className="progress-list">{items.map(([key, label]) => <li key={key}>
      <span>{label}</span><b>{done.has(key) ? 'Complete' : running && run.stage === key ? `${Math.round((run?.progress || 0) * 100)}%` : 'Queued'}</b>
    </li>)}</ul>
    <p>{run?.message || 'Upload candidates, compile Role DNA, then launch ranking.'}</p>
  </section>;
}

function PipelineHealth({ rows, performance }) {
  const confidence = rows.length ? rows.slice(0, 10).reduce((sum, r) => sum + Number(r.confidence || 0), 0) / Math.min(10, rows.length) : 0;
  const risk = rows.length ? rows.slice(0, 10).reduce((sum, r) => sum + Number(r.trap_risk || 0), 0) / Math.min(10, rows.length) : 0;
  return <section className="side-card">
    <div className="card-head"><span>Run performance</span><Pill tone={performance?.status === 'available' ? 'good' : 'neutral'}>{performance?.status || 'Not generated'}</Pill></div>
    <dl className="health-list">
      <div><dt>Signal quality</dt><dd>{pct(confidence)}</dd></div>
      <div><dt>Risk load</dt><dd>{pct(risk)}</dd></div>
      <div><dt>Shortlist</dt><dd>{rows.length || '-'}</dd></div>
      <div><dt>Total runtime</dt><dd>{performance?.timings?.total_runtime_seconds ? `${fmt(performance.timings.total_runtime_seconds, 1)}s` : '-'}</dd></div>
      <div><dt>Prefilter</dt><dd>{performance?.timings?.prefilter_seconds ? `${fmt(performance.timings.prefilter_seconds, 1)}s` : '-'}</dd></div>
      <div><dt>Evidence generation</dt><dd>{performance?.timings?.evidence_generation_seconds ? `${fmt(performance.timings.evidence_generation_seconds, 1)}s` : '-'}</dd></div>
    </dl>
    {performance?.timings?.evidence_generation_seconds && <p>Evidence extraction is the measured bottleneck when it dominates total runtime.</p>}
  </section>;
}

function RoleDNAStudio({ run, dna, setDna, brief, setBrief, assistive, setAssistive, compileDna, compiling, saveDna, rank, ranking, capabilities }) {
  const dimensions = dna?.role_dimensions || [];
  const formula = dna?.ranking_formula?.components || [];
  return <section className="role-studio">
    <div className="studio-top">
      <div>
        <span className="eyebrow">Role DNA</span>
        <h2>{dna?.role_title || 'Role DNA Studio'}</h2>
      </div>
      <small>{dna?.assistive_ai_mode || 'Draft, review, then rank'}</small>
    </div>
    <div className="brief-row">
      <div>
        <b>Role summary</b>
        <textarea value={brief} onChange={(event) => setBrief(event.target.value)} />
      </div>
      <div className="dna-stats">
        <MiniMetric label="Criteria" value={dimensions.length || '-'} />
        <MiniMetric label="Formula parts" value={formula.length || '-'} />
        <MiniMetric label="Risk flags" value={(dna?.risk_flags || []).length || 0} />
      </div>
    </div>
    <div className="dna-actions">
      <label title={capabilities.groq_assist ? 'Groq drafting is configured' : 'Groq drafting not available: GROQ_API_KEY is not configured'}>
        <input type="checkbox" checked={assistive && capabilities.groq_assist} disabled={!capabilities.groq_assist} onChange={(event) => setAssistive(event.target.checked)} />
        Groq assistive drafting {capabilities.groq_assist ? '' : 'not available'}
      </label>
      <button className="primary-button" disabled={!run?.run_id || compiling} onClick={compileDna}><Sparkles size={15} /> {compiling ? 'Compiling...' : 'Compile Role DNA'}</button>
      <button className="soft-button" disabled={!dna} onClick={saveDna}>Save reviewed DNA</button>
      <button className="dark-button" disabled={!run?.candidate_count || !dna || ranking || run?.status !== 'dna_ready'} onClick={rank}><Play size={15} /> Rank</button>
    </div>
    <div className="dna-map">
      <div className="map-cluster left">{dimensions.slice(0, 4).map((d, index) => <div key={d.key} style={{ '--i': index }}><span>{d.label}</span></div>)}</div>
      <div className="core-mark"><SignalRankGlyph /></div>
      <div className="map-cluster right">{dimensions.slice(4, 8).map((d, index) => <div key={d.key} style={{ '--i': index }}><span>{d.label}</span></div>)}</div>
    </div>
    <div className="criteria-board">
      {dimensions.length ? dimensions.map(d => <article key={d.key}>
        <div><b>{d.label}</b><Pill tone={d.required ? 'good' : 'neutral'}>{d.required ? 'Core' : 'Support'}</Pill></div>
        <span>{(d.terms || []).slice(0, 7).join(', ')}</span>
        <em><i style={{ width: `${Math.min(100, Number(d.weight || 0) * 70)}%` }} /></em>
      </article>) : <Skeleton rows={4} />}
    </div>
    <details className="json-review">
      <summary>Review/edit raw JD DNA</summary>
      <textarea value={JSON.stringify(dna || {}, null, 2)} onChange={(event) => {
        try { setDna(JSON.parse(event.target.value)); } catch { /* keep invalid edit local */ }
      }} />
    </details>
  </section>;
}

function SignalRankGlyph() {
  return <svg viewBox="0 0 80 80" aria-hidden="true">
    <path d="M45 14 25 24v18l20-10z" />
    <path d="M55 30 35 40v18l20-10z" />
    <path d="M45 50 25 60v8l20-10z" />
  </svg>;
}

function FitDots({ value }) {
  const filled = Math.max(1, Math.round(Number(value || 0) * 5));
  return <span className="fit-dots">{Array.from({ length: 5 }).map((_, i) => <i key={i} className={i < filled ? 'on' : ''} />)}</span>;
}

function ShortlistTable({ rows, selected, setSelected, sortMode, setSortMode }) {
  const sortedRows = [...rows].sort((a, b) => {
    if (sortMode === 'risk') return Number(a.trap_risk || 0) - Number(b.trap_risk || 0);
    if (sortMode === 'confidence') return Number(b.confidence || 0) - Number(a.confidence || 0);
    return Number(a.rank || 0) - Number(b.rank || 0);
  });
  return <section className="shortlist">
    <div className="table-head">
      <div><span className="eyebrow">Shortlist</span><b>{rows.length || 0} candidates</b></div>
      <div>
        <label className="sort-control"><Settings2 size={14} /><select value={sortMode} onChange={(event) => setSortMode(event.target.value)}><option value="rank">Rank order</option><option value="confidence">Confidence</option><option value="risk">Lowest risk</option></select></label>
      </div>
    </div>
    <div className="shortlist-table">
      <table>
        <thead><tr><th>Rank</th><th>Candidate</th><th>Signal fit</th><th>Experience</th><th>Evidence</th><th>Risks</th><th>Move</th></tr></thead>
        <tbody>{sortedRows.length ? sortedRows.map(row => <tr key={row.candidate_id} className={selected?.candidate_id === row.candidate_id ? 'active' : ''} onClick={() => setSelected(row)}>
          <td>{row.rank}</td>
          <td><div className="candidate-cell"><span className="row-avatar">{initials(row.candidate_id)}</span><div><b>{row.candidate_id}</b><small>{row.archetype || 'Role fit candidate'}</small></div></div></td>
          <td><b className={scoreTone(row.score)}>{Math.round(Number(row.score || 0) * 100)}</b><small>{scoreTone(row.score)}</small></td>
          <td><div className="match-bar"><b>{pct(row.confidence)}</b><span><i style={{ width: pct(row.confidence) }} /></span></div></td>
          <td><div className="evidence-icons"><FileText size={14} />{Math.round(Number(row.verification_strength || 0) * 10)} <Network size={14} />{Math.round(Number(row.technical_fit || 0) * 10)}</div></td>
          <td><FitDots value={1 - Number(row.trap_risk || 0)} /> <small>{Number(row.trap_risk || 0) > .25 ? 'Medium' : 'Low'}</small></td>
          <td><button className="line-button compact" onClick={(event) => { event.stopPropagation(); setSelected(row); }}>Open</button></td>
        </tr>) : <tr><td colSpan="7"><div className="empty-state">Run ranking to generate the evidence-ranked shortlist.</div></td></tr>}</tbody>
      </table>
    </div>
    {rows.length > 8 && <div className="view-all">Showing {rows.length} loaded candidates. Use search and sort to narrow the table.</div>}
  </section>;
}

function CandidateGraph({ graph }) {
  if (!graph?.nodes?.length) return <div className="graph-empty">Select a ranked candidate to see evidence structure.</div>;
  const nodes = graph.nodes.slice(0, 14);
  const positions = {};
  const lanes = { candidate: 40, capability: 160, evidence: 285, risk: 410, verification: 520, verdict: 640 };
  const counts = {};
  nodes.forEach(node => {
    const type = lanes[node.type] ? node.type : 'evidence';
    counts[type] = (counts[type] || 0) + 1;
    positions[node.id] = { x: lanes[type], y: 42 + (counts[type] - 1) * 42, node };
  });
  const edges = (graph.edges || []).filter(e => positions[e.source] && positions[e.target]).slice(0, 22);
  return <svg className="evidence-graph" viewBox="0 0 700 260">
    {edges.map((edge, index) => <line key={index} x1={positions[edge.source].x + 18} y1={positions[edge.source].y} x2={positions[edge.target].x - 18} y2={positions[edge.target].y} />)}
    {Object.values(positions).map(({ x, y, node }) => <g key={node.id} className={`g-node ${node.type}`} transform={`translate(${x},${y})`}>
      <circle r="14" /><text x="20" y="4">{String(node.label || node.type).slice(0, 26)}</text>
    </g>)}
  </svg>;
}

// function CandidateDesk({ selected, detail, explanation, verification, graph, evidence, rawRecord, summary, summarize, summaryLoading, deskOpen, setDeskOpen, clearSelected, capabilities }) {
//   const row = detail || selected;
//   const [tab, setTab] = useState('Overview');
//   useEffect(() => { setTab('Overview'); }, [row?.candidate_id]);
//   // if (!row) return <aside className="candidate-desk empty-desk">Select a candidate to inspect evidence.</aside>;
//   if (!row) {
//     return (
//       <aside className={`candidate-desk empty-desk ${deskOpen ? 'open' : ''}`}>
//         <div className="desk-nav">
//           <span>Candidate Desk</span>
//           <button
//             className="icon-button"
//             onClick={() => {
//               setDeskOpen(false);
//               clearSelected();
//             }}
//           >
//             x
//           </button>
//         </div>

//         <div className="empty-desk-content">
//           Select a candidate to inspect evidence.
//         </div>
//       </aside>
//     );
//   }
//   const risks = explanation?.risk_or_uncertainty || row.dna?.risk_drivers || [];
//   const positives = row.dna?.positive_drivers || [row.top_positive_driver].filter(Boolean);
//   const career = rawRecord?.career_history || [];
//   const signals = rawRecord?.redrob_signals || row.dna?.signals || {};
//   const profile = rawRecord?.profile || {};
//   const tabs = [
//     ['Overview', true],
//     ['Evidence', Boolean(evidence?.evidence_ledger?.length || row.dna?.evidence_ledger?.length)],
//     ['Timeline', career.length > 0],
//     ['Signals', Object.keys(signals || {}).length > 0],
//     ['Resume', Boolean(profile.summary || rawRecord)],
//     ['Questions', Boolean(verification?.questions?.length)],
//     ['Summary', Boolean(summary)],
//   ].filter(([, enabled]) => enabled).map(([name]) => name);
//   const activeTab = tabs.includes(tab) ? tab : 'Overview';
//   const evidenceRows = evidence?.evidence_ledger || row.dna?.evidence_ledger || [];
//   return <aside className={`candidate-desk ${deskOpen ? 'open' : ''}`}>
//     <div className="desk-nav"><span>Candidate Desk</span><button className="icon-button" onClick={() => { setDeskOpen(false); clearSelected(); }}>x</button></div>
//     <div className="profile-head">
//       <span className="profile-avatar">{initials(row.candidate_id)}</span>
//       <div><h2>{row.candidate_id}</h2><p>{row.current_title || row.archetype || 'Candidate profile'}<br />{row.location || 'Location not provided'}</p></div>
//       <div className={`score-ring ${scoreTone(row.score)}`}>{Math.round(Number(row.score || 0) * 100)}</div>
//     </div>
//     <div className="social-row"><span>{profile.current_company || row.current_company || 'Company not provided'}</span></div>
//     <div className="desk-tabs">{tabs.map(name => <button key={name} className={activeTab === name ? 'active' : ''} onClick={() => setTab(name)}>{name}</button>)}</div>
//     <section className="desk-card">
//       {activeTab === 'Overview' && <>
//         <span className="eyebrow">Verdict</span>
//         <h3><ShieldCheck size={16} /> {row.verdict || 'Review'}</h3>
//         <p>{explanation?.why_ranked_here || row.reasoning || 'Ranking explanation will appear after artifacts are generated.'}</p>
//         <div className="desk-grid">
//           <div><b>Top strengths</b>{positives.slice(0, 4).map(x => <Pill key={x} tone="good">{x}</Pill>)}</div>
//           <div><b>Risks & gaps</b>{risks.slice(0, 4).map(x => <Pill key={x} tone="warn">{x}</Pill>)}</div>
//         </div>
//       </>}
//       {activeTab === 'Evidence' && <>
//         <h4>Evidence graph</h4>
//         <CandidateGraph graph={graph} />
//         <h4>Evidence snippets</h4>
//         <ul>{evidenceRows.slice(0, 8).map((item, i) => <li key={i}><b>{item.cluster}</b>: {item.snippet || item.source}</li>)}</ul>
//       </>}
//       {activeTab === 'Timeline' && <ul>{career.map((role, i) => <li key={i}><b>{role.title || 'Role'}</b> at {role.company || 'Unknown company'}: {role.description || 'No description provided.'}</li>)}</ul>}
//       {activeTab === 'Signals' && <dl className="signal-list">{Object.entries(signals).slice(0, 12).map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{typeof value === 'object' ? JSON.stringify(value) : String(value)}</dd></div>)}</dl>}
//       {activeTab === 'Resume' && <div className="resume-block"><p>{profile.summary || 'No profile summary provided.'}</p><p><b>Skills:</b> {(rawRecord?.skills || []).map(s => s.name || s).slice(0, 16).join(', ') || 'Not provided'}</p></div>}
//       {activeTab === 'Questions' && <ul>{(verification?.questions || []).map((q, i) => <li key={i}>{q}</li>)}</ul>}
//       {activeTab === 'Summary' && summary && <div className="resume-block"><p>{summary.summary}</p><p><b>Action:</b> {summary.recommended_action}</p><p><b>Score impact:</b> {summary.score_impact}</p></div>}
//     </section>
//     <section className="next-actions">
//       {capabilities.candidate_profile_export && <button className="soft-button"><FileText size={15} /> Export profile</button>}
//       <button className="dark-button" onClick={summarize} disabled={summaryLoading || !capabilities.candidate_summary}><Sparkles size={15} /> {summaryLoading ? 'Summarizing...' : 'Generate optional summary'}</button>
//       {summary && <p><b>Assistive summary generated.</b> Open the Summary tab to review it. Score impact: {summary.score_impact}.</p>}
//     </section>
//   </aside>;
// }
function CandidateDesk({
  selected,
  detail,
  explanation,
  verification,
  graph,
  evidence,
  rawRecord,
  summary,
  summarize,
  summaryLoading,
  deskOpen,
  setDeskOpen,
  clearSelected,
  capabilities
}) {
  const row = detail || selected;
  const [tab, setTab] = useState('Overview');

  useEffect(() => {
    setTab('Overview');
  }, [row?.candidate_id]);

  if (!row) {
    return (
      <aside className={`candidate-desk empty-desk ${deskOpen ? 'open' : ''}`}>
        <div className="desk-nav">
          <span>Candidate Desk</span>

          <button
            className="icon-button"
            onClick={() => {
              setDeskOpen(false);
              clearSelected();
            }}
            aria-label="Close candidate desk"
          >
            x
          </button>
        </div>

        <div className="empty-desk-content">
          Select a candidate to inspect evidence.
        </div>
      </aside>
    );
  }

  const risks = explanation?.risk_or_uncertainty || row.dna?.risk_drivers || [];
  const positives = row.dna?.positive_drivers || [row.top_positive_driver].filter(Boolean);
  const career = rawRecord?.career_history || [];
  const signals = rawRecord?.redrob_signals || row.dna?.signals || {};
  const profile = rawRecord?.profile || {};

  const tabs = [
    ['Overview', true],
    ['Evidence', Boolean(evidence?.evidence_ledger?.length || row.dna?.evidence_ledger?.length)],
    ['Timeline', career.length > 0],
    ['Signals', Object.keys(signals || {}).length > 0],
    ['Resume', Boolean(profile.summary || rawRecord)],
    ['Questions', Boolean(verification?.questions?.length)],
    ['Summary', Boolean(summary)],
  ]
    .filter(([, enabled]) => enabled)
    .map(([name]) => name);

  const activeTab = tabs.includes(tab) ? tab : 'Overview';
  const evidenceRows = evidence?.evidence_ledger || row.dna?.evidence_ledger || [];

  return (
    <aside className={`candidate-desk ${deskOpen ? 'open' : ''}`}>
      <div className="desk-nav">
        <span>Candidate Desk</span>

        <button
          className="icon-button"
          onClick={() => {
            setDeskOpen(false);
            clearSelected();
          }}
          aria-label="Close candidate desk"
        >
          x
        </button>
      </div>

      <div className="profile-head">
        <span className="profile-avatar">
          {initials(row.candidate_id)}
        </span>

        <div>
          <h2>{row.candidate_id}</h2>
          <p>
            {row.current_title || row.archetype || 'Candidate profile'}
            <br />
            {row.location || 'Location not provided'}
          </p>
        </div>

        <div className={`score-ring ${scoreTone(row.score)}`}>
          {Math.round(Number(row.score || 0) * 100)}
        </div>
      </div>

      <div className="social-row">
        <span>
          {profile.current_company || row.current_company || 'Company not provided'}
        </span>
      </div>

      <div className="desk-tabs">
        {tabs.map(name => (
          <button
            key={name}
            className={activeTab === name ? 'active' : ''}
            onClick={() => setTab(name)}
          >
            {name}
          </button>
        ))}
      </div>

      <section className="desk-card">
        {activeTab === 'Overview' && (
          <>
            <span className="eyebrow">Verdict</span>

            <h3>
              <ShieldCheck size={16} /> {row.verdict || 'Review'}
            </h3>

            <p>
              {explanation?.why_ranked_here ||
                row.reasoning ||
                'Ranking explanation will appear after artifacts are generated.'}
            </p>

            <div className="desk-grid">
              <div>
                <b>Top strengths</b>
                {positives.slice(0, 4).map(x => (
                  <Pill key={x} tone="good">
                    {x}
                  </Pill>
                ))}
              </div>

              <div>
                <b>Risks & gaps</b>
                {risks.slice(0, 4).map(x => (
                  <Pill key={x} tone="warn">
                    {x}
                  </Pill>
                ))}
              </div>
            </div>
          </>
        )}

        {activeTab === 'Evidence' && (
          <>
            <h4>Evidence graph</h4>
            <CandidateGraph graph={graph} />

            <h4>Evidence snippets</h4>
            <ul>
              {evidenceRows.slice(0, 8).map((item, i) => (
                <li key={i}>
                  <b>{item.cluster}</b>: {item.snippet || item.source}
                </li>
              ))}
            </ul>
          </>
        )}

        {activeTab === 'Timeline' && (
          <ul>
            {career.map((role, i) => (
              <li key={i}>
                <b>{role.title || 'Role'}</b> at {role.company || 'Unknown company'}:{' '}
                {role.description || 'No description provided.'}
              </li>
            ))}
          </ul>
        )}

        {activeTab === 'Signals' && (
          <dl className="signal-list">
            {Object.entries(signals).slice(0, 12).map(([key, value]) => (
              <div key={key}>
                <dt>{key.replaceAll('_', ' ')}</dt>
                <dd>
                  {typeof value === 'object'
                    ? JSON.stringify(value)
                    : String(value)}
                </dd>
              </div>
            ))}
          </dl>
        )}

        {activeTab === 'Resume' && (
          <div className="resume-block">
            <p>{profile.summary || 'No profile summary provided.'}</p>

            <p>
              <b>Skills:</b>{' '}
              {(rawRecord?.skills || [])
                .map(s => s.name || s)
                .slice(0, 16)
                .join(', ') || 'Not provided'}
            </p>
          </div>
        )}

        {activeTab === 'Questions' && (
          <ul>
            {(verification?.questions || []).map((q, i) => (
              <li key={i}>{q}</li>
            ))}
          </ul>
        )}

        {activeTab === 'Summary' && summary && (
          <div className="resume-block">
            <p>{summary.summary}</p>
            <p>
              <b>Action:</b> {summary.recommended_action}
            </p>
            <p>
              <b>Score impact:</b> {summary.score_impact}
            </p>
          </div>
        )}
      </section>

      <section className="next-actions">
        {capabilities.candidate_profile_export && (
          <button className="soft-button">
            <FileText size={15} /> Export profile
          </button>
        )}

        <button
          className="dark-button"
          onClick={summarize}
          disabled={summaryLoading || !capabilities.candidate_summary}
        >
          <Sparkles size={15} />{' '}
          {summaryLoading ? 'Summarizing...' : 'Generate optional summary'}
        </button>

        {summary && (
          <p>
            <b>Assistive summary generated.</b> Open the Summary tab to review it.
            Score impact: {summary.score_impact}.
          </p>
        )}
      </section>
    </aside>
  );
}

function CalibrationPanel({ run, uploadLabels, labelFile, setLabelFile, calibration }) {
  const inputRef = useRef(null);
  return <section className="side-card calibration-card">
    <div className="card-head"><span>Calibration</span><small>Diagnostic</small></div>
    <p>This is optional. Labels never auto-train or rewrite ranking weights.</p>
    <button className="upload-target small" onClick={() => inputRef.current?.click()}><UploadCloud size={15} /> {labelFile ? labelFile.name : 'Upload labels CSV'}</button>
    <input hidden ref={inputRef} type="file" accept=".csv" onChange={(event) => setLabelFile(event.target.files?.[0] || null)} />
    <button className="line-button" disabled={!labelFile || !run?.run_id || run.status !== 'completed'} onClick={uploadLabels}>Generate diagnostics</button>
    {calibration ? <dl className="health-list compact">
      <div><dt>Rows</dt><dd>{calibration.rows_read}</dd></div>
      <div><dt>Usable</dt><dd>{calibration.usable_labelled_rows}</dd></div>
      <div><dt>Recheck</dt><dd>{(calibration.candidate_specific_recommendations || []).length}</dd></div>
    </dl> : <p className="warn-text">Upload after ranking. Partial calibration is diagnostic only.</p>}
  </section>;
}

function CompareTray({ selected, rows, comparison, compare, compareRight, setCompareRight, expanded, setExpanded, capabilities }) {
  return <section className={`compare-tray ${expanded ? 'expanded' : 'collapsed'}`}>
    <button className="tray-toggle" onClick={() => setExpanded(!expanded)}>{expanded ? 'Collapse compare' : 'Compare candidates'}</button>
    {expanded && <>
      <div><b>Compare tray</b><span>Uses run compare endpoint</span></div>
      <div className="compare-slot">{selected ? <><span className="row-avatar">{initials(selected.candidate_id)}</span><b>{selected.candidate_id}</b><Pill>{Math.round(Number(selected.score || 0) * 100)}</Pill></> : 'Select a shortlist row'}</div>
      <select value={compareRight} onChange={(event) => setCompareRight(event.target.value)} disabled={!rows.length}>
        <option value="">Add candidate</option>
        {rows.filter(r => r.candidate_id !== selected?.candidate_id).map(row => <option key={row.candidate_id} value={row.candidate_id}>#{row.rank} {row.candidate_id}</option>)}
      </select>
      <button className="dark-button" onClick={compare} disabled={!selected || !compareRight || !capabilities.candidate_compare}><Users size={15} /> Compare</button>
      {comparison && <p>{comparison.higher_ranked_candidate} leads by {fmt(Math.abs(comparison.score_difference_left_minus_right), 3)} score points.</p>}
    </>}
  </section>;
}

function ExportPanel({ run, capabilities }) {
  const generated = new Set(run?.generated_files || []);
  const downloadable = artifacts.filter(name => generated.has(name));
  return <section className="side-card">
    <div className="card-head"><span>Artifacts</span><small>Downloads</small></div>
    {downloadable.length && capabilities.downloads ? <div className="artifact-list">
      {downloadable.map(name => <a key={name} href={`${API}/api/runs/${run?.run_id}/download/${name}`}><Download size={14} /> {name}</a>)}
      <a href={`${API}/api/runs/${run?.run_id}/download-all`}><Download size={14} /> all generated artifacts</a>
    </div> : <p>Run ranking to generate downloadable artifacts.</p>}
  </section>;
}

function MethodNote() {
  return <section className="side-card">
    <div className="card-head"><span>Responsible AI</span><ShieldCheck size={15} /></div>
    <p>SignalRank is decision support. Protected attributes are not scoring inputs. Optional summaries and Groq drafting do not decide ranking outcomes.</p>
  </section>;
}

function App() {
  const [run, setRun] = useState(null);
  const [rows, setRows] = useState([]);
  const [selected, setSelected] = useState(null);
  const [detail, setDetail] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [verification, setVerification] = useState(null);
  const [graph, setGraph] = useState(null);
  const [evidence, setEvidence] = useState(null);
  const [rawRecord, setRawRecord] = useState(null);
  const [performance, setPerformance] = useState(null);
  const [summary, setSummary] = useState(null);
  const [summaryLoading, setSummaryLoading] = useState(false);
  const [candidateFile, setCandidateFile] = useState(null);
  const [labelFile, setLabelFile] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [brief, setBrief] = useState('We need a senior cybersecurity engineer. They should defend systems at scale, design cloud security controls, lead incident response, automate threat detection, understand compliance, and collaborate clearly with product and infrastructure teams.');
  const [dna, setDna] = useState(null);
  const [assistive, setAssistive] = useState(true);
  const [compiling, setCompiling] = useState(false);
  const [ranking, setRanking] = useState(false);
  const [calibration, setCalibration] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [compareRight, setCompareRight] = useState('');
  const [compareExpanded, setCompareExpanded] = useState(false);
  const [deskOpen, setDeskOpen] = useState(false);
  const [capabilities, setCapabilities] = useState(defaultCapabilities);
  const [query, setQuery] = useState('');
  const [sortMode, setSortMode] = useState('rank');
  const [error, setError] = useState('');

  async function createRun() {
    const created = await api('/api/runs', { method: 'POST', body: JSON.stringify({}) });
    setRun(created);
    setRows([]);
    setSelected(null);
    setDna(null);
    setPerformance(null);
    setUploadResult(null);
    setCandidateFile(null);
    setLabelFile(null);
    setComparison(null);
    setError('');
  }

  async function refreshRun(runId = run?.run_id) {
    if (!runId) return null;
    const meta = await api(`/api/runs/${runId}`);
    setRun(meta);
    if (meta.status === 'completed') {
      const nextRows = await api(`/api/runs/${runId}/rankings?limit=100`);
      setRows(nextRows);
      setSelected(prev => prev || nextRows[0] || null);
      setRanking(false);
      api(`/api/runs/${runId}/performance`).then(setPerformance).catch(() => setPerformance(null));
    }
    return meta;
  }

  useEffect(() => {
    api('/api/capabilities').then(payload => setCapabilities({ ...defaultCapabilities, ...payload })).catch(err => setError(err.message));
    createRun().catch(err => setError(err.message));
  }, []);

  useEffect(() => {
    if (!run?.run_id || run.status !== 'running') return undefined;
    const timer = setInterval(() => refreshRun(run.run_id).catch(err => setError(err.message)), 1500);
    return () => clearInterval(timer);
  }, [run?.run_id, run?.status]);

  useEffect(() => {
    if (!run?.run_id || !selected?.candidate_id || run.status !== 'completed') return;
    setSummary(null);
    setEvidence(null);
    setRawRecord(null);
    Promise.all([
      api(`/api/runs/${run.run_id}/rankings/${selected.candidate_id}`),
      api(`/api/runs/${run.run_id}/recruiter-explanation/${selected.candidate_id}`).catch(() => null),
      api(`/api/runs/${run.run_id}/verification/${selected.candidate_id}`).catch(() => null),
      api(`/api/runs/${run.run_id}/evidence-graph/${selected.candidate_id}`).catch(() => null),
      api(`/api/runs/${run.run_id}/evidence/${selected.candidate_id}`).catch(() => null),
      api(`/api/runs/${run.run_id}/candidate-record/${selected.candidate_id}`).catch(() => null),
    ]).then(([d, e, v, g, ev, raw]) => {
      setDetail(d); setExplanation(e); setVerification(v); setGraph(g); setEvidence(ev); setRawRecord(raw); setDeskOpen(true);
    }).catch(err => setError(err.message));
  }, [run?.run_id, run?.status, selected?.candidate_id]);

  async function uploadCandidates() {
    if (!candidateFile || !run?.run_id) return;
    const data = new FormData();
    data.append('file', candidateFile);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API}/api/runs/${run.run_id}/upload-candidates`);
    xhr.upload.onprogress = event => event.lengthComputable && setUploadProgress(Math.round((event.loaded / event.total) * 100));
    xhr.onload = async () => {
      const payload = JSON.parse(xhr.responseText || '{}');
      if (xhr.status >= 400) return setError(payload.detail || 'Upload failed');
      setUploadResult(payload);
      await refreshRun(run.run_id);
    };
    xhr.onerror = () => setError('Upload failed');
    xhr.send(data);
  }

  async function compileDna() {
    try {
      setCompiling(true);
      const payload = await api(`/api/runs/${run.run_id}/compile-jd-dna`, { method: 'POST', body: JSON.stringify({ hiring_needs: brief, assistive_ai_mode: assistive && capabilities.groq_assist }) });
      setDna(payload.jd_dna);
      setRun(prev => ({ ...prev, role_title: payload.jd_dna.role_title, status: payload.status, stage: 'dna_ready' }));
      await refreshRun(run.run_id);
    } catch (err) { setError(err.message); }
    finally { setCompiling(false); }
  }

  async function saveDna() {
    try {
      await api(`/api/runs/${run.run_id}/jd-dna`, { method: 'PUT', body: JSON.stringify(dna || {}) });
      await refreshRun(run.run_id);
    } catch (err) { setError(err.message); }
  }

  async function rank() {
    try {
      setRanking(true);
      await api(`/api/runs/${run.run_id}/rank`, { method: 'POST', body: JSON.stringify({ top_k: 100, prefilter_k: 5000, use_compiled_jd_dna: true }) });
      await refreshRun(run.run_id);
    } catch (err) { setRanking(false); setError(err.message); }
  }

  async function summarize() {
    if (!selected) return;
    try {
      setSummaryLoading(true);
      setSummary(await api(`/api/runs/${run.run_id}/candidates/${selected.candidate_id}/summarize`, { method: 'POST', body: JSON.stringify({}) }));
    } catch (err) { setError(err.message); }
    finally { setSummaryLoading(false); }
  }

  async function uploadLabels() {
    if (!labelFile || !run?.run_id) return;
    try {
      const form = new FormData();
      form.append('file', labelFile);
      const payload = await api(`/api/runs/${run.run_id}/upload-labels`, { method: 'POST', body: form });
      setCalibration(payload.calibration);
      await refreshRun(run.run_id);
    } catch (err) { setError(err.message); }
  }

  async function compare() {
    if (!selected || !compareRight) return;
    try {
      setComparison(await api(`/api/runs/${run.run_id}/compare?left=${encodeURIComponent(selected.candidate_id)}&right=${encodeURIComponent(compareRight)}`));
    } catch (err) { setError(err.message); }
  }

  const selectedCandidate = detail || selected;
  const filteredRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter(row => [
      row.candidate_id,
      row.verdict,
      row.archetype,
      row.top_positive_driver,
      row.top_risk_driver,
      row.reasoning,
    ].some(value => String(value || '').toLowerCase().includes(q)));
  }, [rows, query]);
  const topRows = useMemo(() => filteredRows.slice(0, 20), [filteredRows]);

  return <div className="app-frame">
    <IconRail capabilities={capabilities} />
    <main className="main-surface">
      <CommandBar run={run} createRun={() => createRun().catch(err => setError(err.message))} query={query} setQuery={setQuery} capabilities={capabilities} />
      <WorkflowStrip run={run} capabilities={capabilities} />
      {error && <div className="error-banner"><AlertCircle size={16} /> {error}</div>}
      <div className="operating-floor">
        <aside className="left-stack">
          <UniversePanel run={run} uploadCandidates={uploadCandidates} uploadProgress={uploadProgress} setCandidateFile={setCandidateFile} candidateFile={candidateFile} uploadResult={uploadResult} />
          <RunProgressPanel run={run} />
          <PipelineHealth rows={rows} performance={performance} />
          <CalibrationPanel run={run} uploadLabels={uploadLabels} labelFile={labelFile} setLabelFile={setLabelFile} calibration={calibration} />
        </aside>
        <section className="center-stack">
          <RoleDNAStudio run={run} dna={dna} setDna={setDna} brief={brief} setBrief={setBrief} assistive={assistive} setAssistive={setAssistive} compileDna={compileDna} compiling={compiling} saveDna={saveDna} rank={rank} ranking={ranking} capabilities={capabilities} />
          <ShortlistTable rows={topRows} selected={selected} setSelected={setSelected} sortMode={sortMode} setSortMode={setSortMode} />
        </section>
        <CandidateDesk selected={selectedCandidate} detail={detail} explanation={explanation} verification={verification} graph={graph} evidence={evidence} rawRecord={rawRecord} summary={summary} summarize={summarize} summaryLoading={summaryLoading} deskOpen={deskOpen} setDeskOpen={setDeskOpen} clearSelected={() => { setSelected(null); setDetail(null); }} capabilities={capabilities} />
      </div>
      <div className="below-floor">
        <ExportPanel run={run} capabilities={capabilities} />
        <MethodNote />
      </div>
    </main>
    <CompareTray selected={selected} rows={rows} comparison={comparison} compare={compare} compareRight={compareRight} setCompareRight={setCompareRight} expanded={compareExpanded} setExpanded={setCompareExpanded} capabilities={capabilities} />
  </div>;
}

createRoot(document.getElementById('root')).render(<App />);
