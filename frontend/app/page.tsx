"use client";

import { useCallback, useEffect, useRef, useState } from "react";

// ─────────────────────────────────────────────────────────────────────────────
// TYPES — Review
// ─────────────────────────────────────────────────────────────────────────────
interface Paper {
  paper_id: string;
  title: string;
  authors: string[];
  year: number;
  source: string;
  url: string;
  citation_count: number;
  has_code: boolean;
}

interface Claim {
  paper_id: string;
  subject: string;
  predicate: string;
  object: string;
  confidence: number;
  source_section: string;
}

interface Conflict {
  claim_a: Claim;
  claim_b: Claim;
  conflict_type: "methodology" | "scope" | "temporal" | "dataset";
  severity: number;
  credibility_weighted_score: number;
  explanation: string;
}

interface Citation {
  paper_id: string;
  title: string;
  authors: string[];
  year: number;
  url: string;
  citation_key: string;
}

interface GuardrailResult {
  retrieval_relevance: number;
  claim_extraction_fidelity: number;
  conflict_classification_accuracy: number;
  coverage_completeness: number;
  passed: boolean;
  feedback: string;
}

interface RunMetadata {
  run_id: string;
  total_papers: number;
  total_claims: number;
  total_conflicts: number;
  estimated_cost: number;
  duration_seconds: number | null;
}

interface ReviewResult {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed" | "max_turns_exceeded";
  query: string;
  domain: string;
  sub_queries: string[];
  papers: Paper[];
  claims: Claim[];
  conflicts: Conflict[];
  consensus_scores: Record<string, "strong" | "contested" | "emerging">;
  research_gaps: string[];
  final_review: string | null;
  citations: Citation[];
  guardrail_result: GuardrailResult | null;
  run_metadata: RunMetadata | null;
}

// ─────────────────────────────────────────────────────────────────────────────
// TYPES — Sessions
// ─────────────────────────────────────────────────────────────────────────────
interface SessionSummary {
  session_id: string;
  title: string;
  created_at: number;
  paper_count: number;
  message_count: number;
  batch_count: number;
}

interface SessionBatch {
  batch_id: string;
  uploaded_at: number;
  paper_ids: string[];
}

interface SessionPaper {
  paper_id: string;
  title: string;
  authors: string[];
  year: number;
  source: string;
  url: string;
  abstract: string;
  filename?: string;
  batch_number: number;
}

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  timestamp: number;
}

interface SessionDetail {
  session_id: string;
  title: string;
  created_at: number;
  batches: SessionBatch[];
  papers: SessionPaper[];
  chat_history: ChatMessage[];
}

// ─────────────────────────────────────────────────────────────────────────────
// CONSTANTS
// ─────────────────────────────────────────────────────────────────────────────
const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const CONFLICT_COLORS: Record<string, string> = {
  methodology: "#f87171",
  scope: "#fbbf24",
  temporal: "#a78bfa",
  dataset: "#fb923c",
};

const CONSENSUS_COLORS: Record<string, string> = {
  strong: "#4ade80",
  contested: "#f87171",
  emerging: "#fbbf24",
};

const SOURCE_COLORS: Record<string, string> = {
  arxiv: "#22d3ee",
  pubmed: "#4ade80",
  semantic_scholar: "#a78bfa",
  upload: "#fb923c",
};

const SECTION_COLOR = "#22d3ee";

const EXAMPLE_QUERIES = [
  "What are the methodological differences between BERT and GPT pretraining on downstream NLP tasks?",
  "How do different studies evaluate large language model reasoning capabilities?",
  "What are conflicting findings on transformer attention mechanisms for long-context tasks?",
];

const PIPELINE_STAGES = [
  { num: "01", title: "Decomposer", tag: "PLAN", color: "#22d3ee", desc: "Research question → 4–6 orthogonal sub-queries" },
  { num: "02", title: "ArXiv Retriever", tag: "RETRIEVE", color: "#4ade80", desc: "Parallel fetch per sub-query + semantic re-ranking" },
  { num: "03", title: "PubMed Retriever", tag: "RETRIEVE", color: "#4ade80", desc: "NCBI Entrez API + cosine re-ranking" },
  { num: "04", title: "Extractor", tag: "EXTRACT", color: "#fbbf24", desc: "PaperClaim triples via LLM structured output" },
  { num: "05", title: "Conflict Detector", tag: "ANALYZE", color: "#f87171", desc: "Pairwise claim comparison + credibility weighting" },
  { num: "06", title: "Guardrails", tag: "VERIFY", color: "#a78bfa", desc: "4-dimension LLM scoring — fails route back to supervisor" },
  { num: "07", title: "Synthesizer", tag: "SYNTHESIZE", color: "#fb923c", desc: "Structured review + gap detection + citations" },
];

// ─────────────────────────────────────────────────────────────────────────────
// MICRO-COMPONENTS
// ─────────────────────────────────────────────────────────────────────────────
function Tag({ children, color = SECTION_COLOR }: { children: React.ReactNode; color?: string }) {
  return (
    <span
      className="mono text-[10px] px-2 py-0.5 rounded-sm border font-medium"
      style={{ color, borderColor: color + "44", backgroundColor: color + "10" }}
    >
      {children}
    </span>
  );
}

function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-3 mb-6">
      <span className="text-[10px] mono uppercase tracking-[0.2em] text-[#444] shrink-0">{children}</span>
      <span className="flex-1 h-px bg-[#1a1a1a]" />
    </div>
  );
}

function KpiCard({ label, value, sub, color = "#efefef" }: { label: string; value: string; sub?: string; color?: string }) {
  return (
    <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#2a2a2a] transition-colors">
      <p className="text-[10px] uppercase tracking-widest text-[#444] mono mb-2">{label}</p>
      <p className="text-2xl font-semibold mono" style={{ color }}>{value}</p>
      {sub && <p className="text-[11px] text-[#555] mt-1">{sub}</p>}
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, { color: string; label: string }> = {
    queued:              { color: "#555",    label: "QUEUED" },
    running:             { color: "#fbbf24", label: "RUNNING" },
    completed:           { color: "#4ade80", label: "COMPLETED" },
    failed:              { color: "#f87171", label: "FAILED" },
    max_turns_exceeded:  { color: "#fb923c", label: "MAX TURNS" },
  };
  const { color, label } = map[status] ?? { color: "#555", label: status.toUpperCase() };
  return <Tag color={color}>{label}</Tag>;
}

function ConsensusChip({ level }: { level: string }) {
  const color = CONSENSUS_COLORS[level] ?? "#555";
  return <Tag color={color}>{level.toUpperCase()}</Tag>;
}

function ScoreBar({ label, value }: { label: string; value: number }) {
  const color = value >= 0.7 ? "#4ade80" : value >= 0.5 ? "#fbbf24" : "#f87171";
  return (
    <div className="mb-2">
      <div className="flex justify-between mb-1">
        <span className="text-[11px] text-[#666]">{label}</span>
        <span className="mono text-[11px]" style={{ color }}>{(value * 100).toFixed(0)}%</span>
      </div>
      <div className="h-1.5 bg-[#141414] rounded overflow-hidden">
        <div className="h-full rounded transition-all" style={{ width: `${value * 100}%`, backgroundColor: color }} />
      </div>
    </div>
  );
}

function FilterBtn({
  active, onClick, children, color,
}: { active: boolean; onClick: () => void; children: React.ReactNode; color?: string }) {
  return (
    <button
      onClick={onClick}
      className="px-2.5 py-1 rounded text-[11px] mono border transition-all"
      style={
        active
          ? { background: (color ?? SECTION_COLOR) + "18", borderColor: (color ?? SECTION_COLOR) + "66", color: color ?? SECTION_COLOR }
          : { background: "transparent", borderColor: "#1e1e1e", color: "#555" }
      }
    >
      {children}
    </button>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// SESSIONS TAB
// ─────────────────────────────────────────────────────────────────────────────
function SessionsTab() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSession, setActiveSession] = useState<SessionDetail | null>(null);
  const [loadingSession, setLoadingSession] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [newTitle, setNewTitle] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [backendDown, setBackendDown] = useState(false);

  // Upload state
  const [arxivIds, setArxivIds] = useState("");
  const [arxivQuery, setArxivQuery] = useState("");
  const [arxivDomain, setArxivDomain] = useState("cs.AI");
  const [arxivMax, setArxivMax] = useState(5);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  // Chat state
  const [question, setQuestion] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);

  // Paper view state
  const [expandedPaper, setExpandedPaper] = useState<string | null>(null);

  const loadSessions = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/session`);
      if (res.ok) {
        setSessions(await res.json());
        setBackendDown(false);
      } else {
        setBackendDown(true);
      }
    } catch {
      setBackendDown(true);
    }
  }, []);

  useEffect(() => { loadSessions(); }, [loadSessions]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeSession?.chat_history]);

  async function openSession(id: string) {
    setLoadingSession(true);
    setLoadError(null);
    try {
      const res = await fetch(`${API_BASE}/session/${id}`);
      if (res.ok) setActiveSession(await res.json());
      else setLoadError("Could not load session.");
    } catch {
      setLoadError("Cannot reach backend. Is the server running?");
    }
    setLoadingSession(false);
  }

  async function createSession() {
    if (!newTitle.trim()) return;
    setCreating(true);
    setCreateError(null);
    try {
      const res = await fetch(`${API_BASE}/session`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: newTitle }),
      });
      if (res.ok) {
        const session: SessionDetail = await res.json();
        setActiveSession(session);
        setNewTitle("");
        setBackendDown(false);
        await loadSessions();
      } else {
        const err = await res.json().catch(() => ({}));
        setCreateError(err.detail ?? `Server error ${res.status}`);
      }
    } catch {
      setCreateError(`Cannot reach backend at ${API_BASE}. Check server is running.`);
    }
    setCreating(false);
  }

  async function uploadByQuery() {
    if (!activeSession || !arxivQuery.trim()) return;
    setUploading(true);
    setUploadError(null);
    try {
      const form = new FormData();
      form.append("query", arxivQuery);
      form.append("domain", arxivDomain);
      form.append("max_papers", String(arxivMax));
      const res = await fetch(`${API_BASE}/session/${activeSession.session_id}/upload/query`, {
        method: "POST",
        body: form,
      });
      if (res.ok) {
        setActiveSession(await res.json());
        setArxivQuery("");
        await loadSessions();
      } else {
        const err = await res.json();
        setUploadError(err.detail ?? "Upload failed");
      }
    } catch (e: unknown) {
      setUploadError(e instanceof Error ? e.message : "Upload failed");
    }
    setUploading(false);
  }

  async function uploadPDFs(files: FileList | null) {
    if (!activeSession || !files || files.length === 0) return;
    setUploading(true);
    setUploadError(null);
    try {
      const form = new FormData();
      Array.from(files).forEach(f => form.append("files", f));
      const res = await fetch(`${API_BASE}/session/${activeSession.session_id}/upload/pdf`, {
        method: "POST",
        body: form,
      });
      if (res.ok) {
        setActiveSession(await res.json());
        await loadSessions();
      } else {
        const err = await res.json();
        setUploadError(err.detail ?? "Upload failed");
      }
    } catch (e: unknown) {
      setUploadError(e instanceof Error ? e.message : "Upload failed");
    }
    setUploading(false);
  }

  async function sendQuestion() {
    if (!activeSession || !question.trim() || chatLoading) return;
    const q = question;
    setQuestion("");
    setChatLoading(true);

    // Optimistic update
    setActiveSession(prev => prev ? {
      ...prev,
      chat_history: [...prev.chat_history, { role: "user" as const, content: q, timestamp: Date.now() / 1000 }],
    } : prev);

    setChatError(null);
    try {
      const res = await fetch(`${API_BASE}/session/${activeSession.session_id}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      if (res.ok) {
        const { answer } = await res.json();
        setActiveSession(prev => prev ? {
          ...prev,
          chat_history: [
            ...prev.chat_history,
            { role: "assistant" as const, content: answer, timestamp: Date.now() / 1000 },
          ],
        } : prev);
        await loadSessions();
      } else {
        const err = await res.json().catch(() => ({}));
        setChatError(err.detail ?? `Server error ${res.status}`);
      }
    } catch {
      setChatError(`Cannot reach backend at ${API_BASE}.`);
    }
    setChatLoading(false);
  }

  async function uploadByIds() {
    if (!activeSession || !arxivIds.trim()) return;
    const ids = arxivIds
      .split(/[\n,]+/)
      .map(s => s.trim())
      .filter(Boolean);
    if (ids.length === 0) return;
    setUploading(true);
    setUploadError(null);
    try {
      const res = await fetch(`${API_BASE}/session/${activeSession.session_id}/upload/arxiv`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ arxiv_ids: ids }),
      });
      if (res.ok) {
        setActiveSession(await res.json());
        setArxivIds("");
        await loadSessions();
      } else {
        const err = await res.json().catch(() => ({}));
        setUploadError(err.detail ?? "Upload failed");
      }
    } catch (e: unknown) {
      setUploadError(e instanceof Error ? e.message : "Upload failed");
    }
    setUploading(false);
  }

  async function deleteSession(id: string) {
    try {
      await fetch(`${API_BASE}/session/${id}`, { method: "DELETE" });
    } catch { /* best-effort */ }
    if (activeSession?.session_id === id) setActiveSession(null);
    await loadSessions();
  }

  const batchColors = ["#22d3ee", "#4ade80", "#fbbf24", "#a78bfa", "#fb923c", "#f87171"];

  if (!activeSession) {
    // ── Session list + create ──
    return (
      <div className="space-y-8">
        <SectionLabel>Sessions · persistent paper conversations</SectionLabel>

        {/* Backend down banner */}
        {backendDown && (
          <div className="bg-[#f8717118] border border-[#f8717166] rounded-lg px-4 py-3 text-[12px] mono text-[#f87171]">
            Cannot reach backend at <span className="font-bold">{API_BASE}</span>. Make sure the server is running.
          </div>
        )}

        {/* Create new */}
        <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5">
          <p className="text-[11px] mono text-[#444] uppercase tracking-wider mb-3">New Session</p>
          <div className="flex gap-3">
            <input
              className="flex-1 bg-[#0a0a0a] border border-[#1e1e1e] rounded-lg px-3 py-2 text-[#ddd] text-sm focus:outline-none focus:border-[#22d3ee] transition-colors"
              placeholder="Session title (e.g. 'Transformer Architectures Survey')"
              value={newTitle}
              onChange={e => setNewTitle(e.target.value)}
              onKeyDown={e => e.key === "Enter" && createSession()}
            />
            <button
              onClick={createSession}
              disabled={creating || !newTitle.trim()}
              className="px-5 py-2 rounded-lg text-sm mono font-semibold transition-all disabled:opacity-40"
              style={{ background: "#22d3ee18", border: "1px solid #22d3ee66", color: "#22d3ee" }}
            >
              {creating ? "creating…" : "create →"}
            </button>
          </div>
          {createError && (
            <p className="mt-2 text-[11px] mono text-[#f87171]">{createError}</p>
          )}
        </div>

        {/* Session list */}
        {sessions.length === 0 ? (
          <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-10 text-center">
            <p className="text-[#444] mono text-sm">No sessions yet. Create one above.</p>
            <p className="text-[11px] text-[#333] mt-2">Upload papers and chat with them across multiple visits.</p>
          </div>
        ) : (
          <div className="space-y-2">
            {sessions.map(s => (
              <div
                key={s.session_id}
                className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#252525] transition-all cursor-pointer"
                onClick={() => openSession(s.session_id)}
              >
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <p className="text-sm font-semibold text-[#ddd] mb-1">{s.title}</p>
                    <div className="flex gap-3 text-[10px] mono text-[#444]">
                      <span>{s.paper_count} papers</span>
                      <span>{s.batch_count} batches</span>
                      <span>{s.message_count} messages</span>
                      <span>{new Date(s.created_at * 1000).toLocaleDateString()}</span>
                    </div>
                  </div>
                  <div className="flex gap-2 shrink-0">
                    <button
                      onClick={e => { e.stopPropagation(); deleteSession(s.session_id); }}
                      className="text-[10px] mono text-[#333] hover:text-[#f87171] transition-colors px-2 py-1"
                    >
                      delete
                    </button>
                    <span className="text-[11px] mono text-[#22d3ee]">open →</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
        {loadingSession && <p className="text-[11px] mono text-[#444] animate-pulse">Loading session…</p>}
        {loadError && (
          <p className="text-[11px] mono text-[#f87171]">{loadError}</p>
        )}
      </div>
    );
  }

  // ── Active session detail ──
  const batchMap: Record<string, number> = {};
  activeSession.batches.forEach((b, i) => b.paper_ids.forEach(pid => (batchMap[pid] = i + 1)));

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between gap-4">
        <div>
          <button
            onClick={() => { setActiveSession(null); loadSessions(); }}
            className="text-[11px] mono text-[#444] hover:text-[#22d3ee] transition-colors mb-2 block"
          >
            ← back to sessions
          </button>
          <h2 className="text-lg font-bold text-[#ddd]">{activeSession.title}</h2>
          <p className="text-[11px] mono text-[#444]">
            {activeSession.papers.length} papers · {activeSession.batches.length} batches · {activeSession.chat_history.length} messages
          </p>
        </div>
        <div className="flex gap-2">
          {activeSession.batches.map((b, i) => (
            <Tag key={b.batch_id} color={batchColors[i % batchColors.length]}>
              Batch {i + 1} · {b.paper_ids.length}p
            </Tag>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

        {/* ── LEFT: Upload + Papers ── */}
        <div className="lg:col-span-1 space-y-4">

          {/* Upload section */}
          <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4">
            <p className="text-[11px] mono text-[#444] uppercase tracking-wider mb-3">
              Add Papers {activeSession.batches.length > 0 ? `· Batch ${activeSession.batches.length + 1}` : "· Batch 1"}
            </p>

            {/* PDF drag & drop */}
            <div
              className="border border-dashed rounded-lg p-4 text-center mb-3 transition-colors cursor-pointer"
              style={{ borderColor: dragOver ? "#22d3ee66" : "#1e1e1e", background: dragOver ? "#22d3ee08" : "transparent" }}
              onDragOver={e => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={e => { e.preventDefault(); setDragOver(false); uploadPDFs(e.dataTransfer.files); }}
              onClick={() => fileInputRef.current?.click()}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf"
                multiple
                className="hidden"
                onChange={e => uploadPDFs(e.target.files)}
              />
              <p className="text-[11px] mono text-[#444]">
                {uploading ? "uploading…" : "drag & drop PDFs or click to browse"}
              </p>
              <p className="text-[10px] text-[#333] mt-1">Multiple files supported</p>
            </div>

            {/* ArXiv by ID */}
            <div className="space-y-2">
              <p className="text-[10px] mono text-[#333] uppercase tracking-wider">or by ArXiv ID</p>
              <textarea
                className="w-full bg-[#0a0a0a] border border-[#1e1e1e] rounded px-3 py-2 text-[#ddd] text-[12px] resize-none focus:outline-none focus:border-[#22d3ee] transition-colors"
                rows={2}
                placeholder={"e.g. 1706.03762, 2303.08774\n(comma or newline separated)"}
                value={arxivIds}
                onChange={e => setArxivIds(e.target.value)}
              />
              <button
                onClick={uploadByIds}
                disabled={uploading || !arxivIds.trim()}
                className="w-full py-2 rounded text-[11px] mono transition-all disabled:opacity-40"
                style={{ background: "#22d3ee10", border: "1px solid #22d3ee33", color: "#22d3ee" }}
              >
                {uploading ? "fetching…" : "fetch by ID →"}
              </button>
            </div>

            {/* ArXiv query */}
            <div className="space-y-2">
              <p className="text-[10px] mono text-[#333] uppercase tracking-wider">or search ArXiv</p>
              <input
                className="w-full bg-[#0a0a0a] border border-[#1e1e1e] rounded px-3 py-2 text-[#ddd] text-[12px] focus:outline-none focus:border-[#22d3ee] transition-colors"
                placeholder="e.g. attention mechanism transformers"
                value={arxivQuery}
                onChange={e => setArxivQuery(e.target.value)}
                onKeyDown={e => e.key === "Enter" && uploadByQuery()}
              />
              <div className="flex gap-2">
                <select
                  value={arxivDomain}
                  onChange={e => setArxivDomain(e.target.value)}
                  className="flex-1 bg-[#0a0a0a] border border-[#1e1e1e] rounded px-2 py-1.5 text-[#888] text-[11px] focus:outline-none"
                >
                  {["cs.AI","cs.CL","cs.LG","cs.CV","q-bio","stat.ML"].map(d => (
                    <option key={d} value={d}>{d}</option>
                  ))}
                </select>
                <select
                  value={arxivMax}
                  onChange={e => setArxivMax(Number(e.target.value))}
                  className="bg-[#0a0a0a] border border-[#1e1e1e] rounded px-2 py-1.5 text-[#888] text-[11px] focus:outline-none"
                >
                  {[3, 5, 10, 15].map(n => <option key={n} value={n}>{n} papers</option>)}
                </select>
              </div>
              <button
                onClick={uploadByQuery}
                disabled={uploading || !arxivQuery.trim()}
                className="w-full py-2 rounded text-[11px] mono transition-all disabled:opacity-40"
                style={{ background: "#4ade8010", border: "1px solid #4ade8033", color: "#4ade80" }}
              >
                {uploading ? "fetching…" : "fetch & add to session →"}
              </button>
            </div>

            {uploadError && (
              <p className="text-[10px] text-[#f87171] mono mt-2">{uploadError}</p>
            )}
          </div>

          {/* Papers list */}
          {activeSession.papers.length > 0 && (
            <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4">
              <p className="text-[11px] mono text-[#444] uppercase tracking-wider mb-3">
                Papers ({activeSession.papers.length})
              </p>
              <div className="space-y-2 max-h-[400px] overflow-y-auto pr-1">
                {activeSession.papers.map(p => {
                  const batchNum = batchMap[p.paper_id] ?? p.batch_number;
                  const batchColor = batchColors[(batchNum - 1) % batchColors.length];
                  const isExpanded = expandedPaper === p.paper_id;
                  return (
                    <div
                      key={p.paper_id}
                      className="border border-[#1a1a1a] rounded p-3 hover:border-[#252525] transition-colors"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2 mb-1">
                            <Tag color={batchColor}>B{batchNum}</Tag>
                            <Tag color={SOURCE_COLORS[p.source] ?? "#555"}>{p.source}</Tag>
                          </div>
                          {p.url ? (
                            <a href={p.url} target="_blank" rel="noopener noreferrer"
                              className="text-[11px] text-[#ddd] hover:text-[#22d3ee] transition-colors font-medium line-clamp-2">
                              {p.title}
                            </a>
                          ) : (
                            <p className="text-[11px] text-[#ddd] font-medium line-clamp-2">{p.title}</p>
                          )}
                          {p.authors.length > 0 && (
                            <p className="text-[10px] text-[#444] mt-0.5">
                              {p.authors.slice(0, 2).join(", ")}{p.authors.length > 2 ? " et al." : ""}
                              {p.year ? ` · ${p.year}` : ""}
                            </p>
                          )}
                        </div>
                        <button
                          onClick={() => setExpandedPaper(isExpanded ? null : p.paper_id)}
                          className="text-[10px] text-[#333] hover:text-[#22d3ee] mono shrink-0"
                        >
                          {isExpanded ? "▲" : "▼"}
                        </button>
                      </div>
                      {isExpanded && p.abstract && (
                        <p className="text-[10px] text-[#555] mt-2 leading-relaxed border-t border-[#111] pt-2">
                          {p.abstract.slice(0, 400)}{p.abstract.length > 400 ? "…" : ""}
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* ── RIGHT: Chat ── */}
        <div className="lg:col-span-2 flex flex-col bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden" style={{ minHeight: "600px" }}>
          <div className="px-4 py-3 border-b border-[#1a1a1a] flex items-center justify-between">
            <div>
              <p className="text-[11px] mono text-[#444] uppercase tracking-wider">Chat with Papers</p>
              {activeSession.papers.length === 0 && (
                <p className="text-[10px] text-[#333] mt-0.5">Upload papers first to start a conversation.</p>
              )}
            </div>
            <Tag color="#22d3ee">{activeSession.papers.length} papers in context</Tag>
          </div>

          {/* Message history */}
          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {activeSession.chat_history.length === 0 ? (
              <div className="text-center py-12">
                <p className="text-[#333] mono text-sm">No messages yet.</p>
                {activeSession.papers.length > 0 ? (
                  <div className="mt-4 space-y-2">
                    <p className="text-[11px] text-[#333]">Try asking:</p>
                    {[
                      "What are the main findings across all papers?",
                      "Are there any contradictions or conflicting results?",
                      "What research gaps do these papers suggest?",
                      "Compare the methodologies used in these papers.",
                    ].map((q, i) => (
                      <button
                        key={i}
                        onClick={() => setQuestion(q)}
                        className="block w-full text-left text-[11px] mono text-[#444] hover:text-[#22d3ee] border border-[#1a1a1a] hover:border-[#22d3ee22] rounded px-3 py-2 transition-colors"
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                ) : null}
              </div>
            ) : (
              activeSession.chat_history.map((msg, i) => (
                <div key={i} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
                  <div
                    className={`max-w-[85%] rounded-lg px-4 py-3 text-[12px] leading-relaxed ${
                      msg.role === "user"
                        ? "bg-[#22d3ee12] border border-[#22d3ee22] text-[#ccc]"
                        : "bg-[#141414] border border-[#1e1e1e] text-[#aaa]"
                    }`}
                  >
                    <p className="text-[9px] mono uppercase tracking-wider mb-1.5" style={{ color: msg.role === "user" ? "#22d3ee66" : "#444" }}>
                      {msg.role === "user" ? "you" : "assistant"}
                    </p>
                    <div className="whitespace-pre-wrap">
                      {msg.content.split("\n").map((line, li) => {
                        if (line.startsWith("## ")) return <p key={li} className="font-semibold text-[#ddd] mt-3 mb-1">{line.slice(3)}</p>;
                        if (line.startsWith("### ")) return <p key={li} className="font-medium text-[#bbb] mt-2 mb-0.5">{line.slice(4)}</p>;
                        if (line.startsWith("**") && line.endsWith("**")) return <p key={li} className="font-semibold text-[#ccc]">{line.slice(2, -2)}</p>;
                        if (line.startsWith("- ") || line.startsWith("• ")) return <p key={li} className="ml-3 before:content-['•'] before:mr-1.5 before:text-[#444]">{line.slice(2)}</p>;
                        if (!line.trim()) return <br key={li} />;
                        return <span key={li}>{line}<br /></span>;
                      })}
                    </div>
                    <p className="text-[9px] mono text-[#333] mt-2">
                      {new Date(msg.timestamp * 1000).toLocaleTimeString()}
                    </p>
                  </div>
                </div>
              ))
            )}
            {chatLoading && (
              <div className="flex justify-start">
                <div className="bg-[#141414] border border-[#1e1e1e] rounded-lg px-4 py-3">
                  <div className="flex gap-1">
                    {[0, 1, 2].map(i => (
                      <div key={i} className="w-1.5 h-1.5 rounded-full bg-[#444] animate-pulse" style={{ animationDelay: `${i * 0.15}s` }} />
                    ))}
                  </div>
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          {/* Input */}
          <div className="p-3 border-t border-[#1a1a1a]">
            <div className="flex gap-2">
              <textarea
                className="flex-1 bg-[#0a0a0a] border border-[#1e1e1e] rounded-lg px-3 py-2.5 text-[#ddd] text-[12px] resize-none focus:outline-none focus:border-[#22d3ee] transition-colors"
                rows={2}
                placeholder={activeSession.papers.length === 0 ? "Upload papers first…" : "Ask about the papers… (Enter to send)"}
                value={question}
                disabled={activeSession.papers.length === 0 || chatLoading}
                onChange={e => setQuestion(e.target.value)}
                onKeyDown={e => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    sendQuestion();
                  }
                }}
              />
              <button
                onClick={sendQuestion}
                disabled={!question.trim() || chatLoading || activeSession.papers.length === 0}
                className="px-4 rounded-lg text-sm mono font-semibold transition-all disabled:opacity-30 shrink-0"
                style={{ background: "#22d3ee18", border: "1px solid #22d3ee66", color: "#22d3ee" }}
              >
                {chatLoading ? "…" : "→"}
              </button>
            </div>
            {chatError && (
              <p className="text-[11px] mono text-[#f87171] mt-1.5">{chatError}</p>
            )}
            {!chatError && (
              <p className="text-[9px] mono text-[#333] mt-1.5">Enter to send · Shift+Enter for newline · context persists across visits</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// MAIN PAGE
// ─────────────────────────────────────────────────────────────────────────────
export default function Dashboard() {
  return (
    <div className="min-h-screen bg-[#080808] text-[#efefef]">

      {/* ── NAV ── */}
      <nav className="sticky top-0 z-50 border-b border-[#161616] bg-[#080808]/96 backdrop-blur-sm">
        <div className="max-w-7xl mx-auto px-4 h-12 flex items-center justify-between">
          <span className="mono text-[#22d3ee] font-bold text-sm tracking-tight">LIT_REVIEW_AGENT</span>
          <div className="flex items-center gap-2">
            <Tag color="#4ade80">LangGraph</Tag>
            <Tag color="#22d3ee">Nemotron</Tag>
            <Tag color="#a78bfa">pgvector</Tag>
          </div>
        </div>
      </nav>

      <div className="max-w-7xl mx-auto px-4 py-10 space-y-16">
        <SessionsTab />
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// LEGACY REVIEW (kept for API; not rendered in main UI)
// ─────────────────────────────────────────────────────────────────────────────
function _ReviewPage() {
  const [query, setQuery]         = useState("");
  const [domain, setDomain]       = useState("cs.CL");
  const [maxPapers, setMaxPapers] = useState(20);
  const [sources, setSources]     = useState<string[]>(["arxiv"]);
  const [citationTraversal, setCitationTraversal] = useState(false);

  const [jobId, setJobId]         = useState<string | null>(null);
  const [result, setResult]       = useState<ReviewResult | null>(null);
  const [polling, setPolling]     = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError]         = useState<string | null>(null);

  const [openConflict, setOpenConflict] = useState<number | null>(null);
  const [activeTab, setActiveTab]       = useState<"review" | "claims" | "conflicts" | "citations">("review");
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
    setPolling(false);
  }, []);

  useEffect(() => {
    if (!jobId || !polling) return;
    pollRef.current = setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE}/review/${jobId}`);
        if (!res.ok) return;
        const data: ReviewResult = await res.json();
        setResult(data);
        if (["completed", "failed", "max_turns_exceeded"].includes(data.status)) {
          stopPolling();
        }
      } catch { /* ignore */ }
    }, 3000);
    return stopPolling;
  }, [jobId, polling, stopPolling]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!query.trim()) return;
    setError(null);
    setResult(null);
    setJobId(null);
    setSubmitting(true);

    try {
      const res = await fetch(`${API_BASE}/review/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          domain,
          max_papers: maxPapers,
          retrieval_sources: sources,
          enable_citation_traversal: citationTraversal,
        }),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail ?? "Submission failed");
      }
      const { job_id } = await res.json();
      setJobId(job_id);
      setPolling(true);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setSubmitting(false);
    }
  }

  function toggleSource(s: string) {
    setSources(prev =>
      prev.includes(s) ? prev.filter(x => x !== s) : [...prev, s]
    );
  }

  const isRunning = result?.status === "running" || polling;
  const isDone = result?.status === "completed";

  return (
    <div className="max-w-7xl mx-auto px-4 py-10 space-y-16">
      <>
            {/* ═══ HERO ═══ */}
            <section className="fade-up">
              <div className="flex flex-wrap gap-2 mb-5">
                {[["Python 3.11","#22d3ee"],["LangGraph","#4ade80"],["Nemotron","#a78bfa"],["FastAPI","#fbbf24"],["pgvector","#f472b6"],["Redis","#fb923c"]].map(([l, c]) => (
                  <Tag key={l} color={c}>{l}</Tag>
                ))}
              </div>
              <h1 className="text-3xl sm:text-4xl font-bold tracking-tight mb-2">
                Scientific Literature Review Agent
              </h1>
              <p className="text-[#555] max-w-2xl text-sm leading-relaxed mb-6">
                Plan-and-Execute + RAG over ArXiv and PubMed. Decomposes any research question into
                sub-queries, retrieves papers in parallel, extracts structured claims, detects
                methodological conflicts, and synthesizes a reviewed report with consensus scores.
              </p>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {[
                  { l: "Architecture",   v: "Plan+Execute",   c: "#22d3ee" },
                  { l: "LLM",            v: "Nemotron",       c: "#4ade80" },
                  { l: "Vector Store",   v: "pgvector",       c: "#fbbf24" },
                  { l: "Agent Nodes",    v: "7 nodes",        c: "#a78bfa" },
                ].map(({ l, v, c }) => (
                  <div key={l} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg px-4 py-3">
                    <p className="text-[10px] mono uppercase text-[#444] mb-1">{l}</p>
                    <p className="mono font-semibold text-lg" style={{ color: c }}>{v}</p>
                  </div>
                ))}
              </div>
            </section>

            {/* ═══ SUBMIT ═══ */}
            <section id="submit">
              <SectionLabel>Submit Review · research question → structured output</SectionLabel>

              <form onSubmit={handleSubmit} className="space-y-4">
                <div>
                  <label className="text-[11px] mono text-[#444] uppercase tracking-wider block mb-2">Research Question</label>
                  <textarea
                    className="w-full bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg px-4 py-3 text-[#ddd] text-sm resize-none focus:outline-none focus:border-[#22d3ee] transition-colors"
                    rows={3}
                    placeholder="e.g. What are the methodological differences between BERT and GPT pretraining?"
                    value={query}
                    onChange={e => setQuery(e.target.value)}
                  />
                  <div className="flex gap-2 mt-2 flex-wrap">
                    {EXAMPLE_QUERIES.map((q, i) => (
                      <button
                        key={i}
                        type="button"
                        onClick={() => setQuery(q)}
                        className="text-[10px] mono text-[#444] hover:text-[#22d3ee] border border-[#1e1e1e] hover:border-[#22d3ee33] px-2 py-1 rounded transition-colors"
                      >
                        example {i + 1} ↗
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  <div>
                    <label className="text-[11px] mono text-[#444] uppercase tracking-wider block mb-2">Domain</label>
                    <select
                      value={domain}
                      onChange={e => setDomain(e.target.value)}
                      className="w-full bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg px-3 py-2 text-[#ddd] text-sm focus:outline-none focus:border-[#22d3ee] transition-colors"
                    >
                      {["cs.CL","cs.AI","cs.LG","cs.CV","q-bio","stat.ML","eess.SP"].map(d => (
                        <option key={d} value={d}>{d}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="text-[11px] mono text-[#444] uppercase tracking-wider block mb-2">Max Papers</label>
                    <input
                      type="number"
                      min={1} max={100}
                      value={maxPapers}
                      onChange={e => setMaxPapers(Number(e.target.value))}
                      className="w-full bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg px-3 py-2 text-[#ddd] text-sm focus:outline-none focus:border-[#22d3ee] transition-colors"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] mono text-[#444] uppercase tracking-wider block mb-2">Sources</label>
                    <div className="flex gap-2">
                      {["arxiv","pubmed"].map(s => (
                        <FilterBtn key={s} active={sources.includes(s)} onClick={() => toggleSource(s)} color={SOURCE_COLORS[s]}>{s}</FilterBtn>
                      ))}
                      <FilterBtn active={citationTraversal} onClick={() => setCitationTraversal(v => !v)} color="#a78bfa">citations</FilterBtn>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-4">
                  <button
                    type="submit"
                    disabled={submitting || isRunning || !query.trim()}
                    className="px-6 py-2.5 rounded-lg font-semibold text-sm mono transition-all disabled:opacity-40"
                    style={{ background: "#22d3ee18", border: "1px solid #22d3ee66", color: "#22d3ee" }}
                  >
                    {submitting ? "submitting…" : isRunning ? "running…" : "run review →"}
                  </button>
                  {jobId && (
                    <span className="text-[11px] mono text-[#444]">
                      job: <span className="text-[#666]">{jobId.slice(0, 8)}…</span>
                    </span>
                  )}
                  {result && <StatusBadge status={result.status} />}
                </div>

                {error && (
                  <div className="bg-[#1a0a0a] border border-[#f8717133] rounded-lg px-4 py-3 text-[#f87171] text-[12px] mono">
                    {error}
                  </div>
                )}
              </form>

              {isRunning && !isDone && (
                <div className="mt-4 bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg px-4 py-3">
                  <div className="flex items-center gap-3">
                    <div className="w-2 h-2 rounded-full bg-[#fbbf24] animate-pulse" />
                    <p className="text-[11px] mono text-[#555]">
                      Agent running · polling every 3s · status: <span className="text-[#fbbf24]">{result?.status ?? "queued"}</span>
                      {result?.sub_queries?.length ? ` · ${result.sub_queries.length} sub-queries` : ""}
                      {result?.papers?.length ? ` · ${result.papers.length} papers` : ""}
                    </p>
                  </div>
                </div>
              )}
            </section>

            {/* ═══ PIPELINE ═══ */}
            <section id="pipeline">
              <SectionLabel>Pipeline · 7 agent nodes · Plan-and-Execute + RAG</SectionLabel>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 mb-6">
                {PIPELINE_STAGES.map(stage => (
                  <div key={stage.num} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#252525] transition-all">
                    <div className="flex items-start justify-between mb-3">
                      <span className="mono text-3xl font-bold" style={{ color: stage.color + "28" }}>{stage.num}</span>
                      <Tag color={stage.color}>{stage.tag}</Tag>
                    </div>
                    <h3 className="font-semibold text-sm text-[#ddd] mb-1">{stage.title}</h3>
                    <p className="text-[11px] text-[#555] leading-relaxed">{stage.desc}</p>
                  </div>
                ))}
              </div>
              <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5">
                <p className="text-sm font-semibold text-[#ccc] mb-4">Agent Topology</p>
                <pre className="code-block text-[11px] text-[#555] leading-loose">{`Research Question
        │
        ▼
 [Decomposer] ──► sub_queries[]
        │
   ┌────┴────────────────────────┐
   ▼                             ▼
[ArXiv Retriever]        [PubMed Retriever]   ← parallel fan-out
        │                             │
        └──────────┬──────────────────┘
                   ▼
         [Citation Traverser]   ← optional multi-hop refs
                   │
                   ▼
            [Extractor]         ← PaperClaim triples
                   │
                   ▼
         [Conflict Detector]    ← pairwise + credibility weighting
                   │
                   ▼
          [Guardrails Node]     ← fails? → back to Supervisor
                   │ passes (all dims ≥ 0.7)
                   ▼
           [Synthesizer]        ← structured review + citations`}</pre>
              </div>
            </section>

            {/* ═══ RESULTS ═══ */}
            {result && (
              <section id="results">
                <SectionLabel>Results · {result.query.slice(0, 60)}{result.query.length > 60 ? "…" : ""}</SectionLabel>

                <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3 mb-6">
                  <KpiCard label="Status" value={result.status.replace("_", " ")} color={result.status === "completed" ? "#4ade80" : "#fbbf24"} />
                  <KpiCard label="Papers" value={`${result.papers.length}`} color="#22d3ee" sub="retrieved" />
                  <KpiCard label="Claims" value={`${result.claims.length}`} color="#a78bfa" sub="extracted" />
                  <KpiCard label="Conflicts" value={`${result.conflicts.length}`} color="#f87171" sub="detected" />
                  <KpiCard label="Gaps" value={`${result.research_gaps.length}`} color="#fbbf24" sub="identified" />
                  <KpiCard
                    label="Duration"
                    value={result.run_metadata?.duration_seconds ? `${result.run_metadata.duration_seconds.toFixed(0)}s` : "—"}
                    color="#fb923c"
                  />
                </div>

                {result.sub_queries.length > 0 && (
                  <div className="mb-6 bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4">
                    <p className="text-[11px] mono text-[#444] uppercase tracking-wider mb-3">Decomposed Sub-queries</p>
                    <ol className="space-y-2">
                      {result.sub_queries.map((q, i) => (
                        <li key={i} className="flex gap-3 text-[12px]">
                          <span className="mono text-[#444] shrink-0">{String(i + 1).padStart(2, "0")}</span>
                          <span className="text-[#888]">{q}</span>
                        </li>
                      ))}
                    </ol>
                  </div>
                )}

                {result.guardrail_result && (
                  <div className="mb-6 bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4">
                    <div className="flex items-center justify-between mb-3">
                      <p className="text-sm font-semibold text-[#ccc]">Guardrails Score</p>
                      <Tag color={result.guardrail_result.passed ? "#4ade80" : "#f87171"}>
                        {result.guardrail_result.passed ? "PASSED" : "FAILED"}
                      </Tag>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <ScoreBar label="Retrieval Relevance" value={result.guardrail_result.retrieval_relevance} />
                        <ScoreBar label="Claim Extraction Fidelity" value={result.guardrail_result.claim_extraction_fidelity} />
                      </div>
                      <div>
                        <ScoreBar label="Conflict Classification Accuracy" value={result.guardrail_result.conflict_classification_accuracy} />
                        <ScoreBar label="Coverage Completeness" value={result.guardrail_result.coverage_completeness} />
                      </div>
                    </div>
                    {result.guardrail_result.feedback && (
                      <p className="text-[11px] text-[#555] mt-3 italic">{result.guardrail_result.feedback}</p>
                    )}
                  </div>
                )}

                <div className="flex gap-1 mb-4 border-b border-[#1a1a1a] pb-3">
                  {(["review","claims","conflicts","citations"] as const).map(tab => (
                    <button
                      key={tab}
                      onClick={() => setActiveTab(tab)}
                      className="px-3 py-1.5 rounded text-[11px] mono transition-all"
                      style={
                        activeTab === tab
                          ? { background: "#22d3ee18", border: "1px solid #22d3ee66", color: "#22d3ee" }
                          : { background: "transparent", border: "1px solid #1e1e1e", color: "#555" }
                      }
                    >
                      {tab} {tab === "claims" ? `(${result.claims.length})` : tab === "conflicts" ? `(${result.conflicts.length})` : tab === "citations" ? `(${result.citations.length})` : ""}
                    </button>
                  ))}
                </div>

                {activeTab === "review" && result.final_review && (
                  <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-6">
                    <div className="prose prose-sm prose-invert max-w-none">
                      {result.final_review.split("\n").map((line, i) => {
                        if (line.startsWith("## ")) return <h2 key={i} className="text-[#ccc] font-semibold mt-4 mb-2">{line.slice(3)}</h2>;
                        if (line.startsWith("### ")) return <h3 key={i} className="text-[#aaa] font-medium mt-3 mb-1">{line.slice(4)}</h3>;
                        if (line.startsWith("**") && line.endsWith("**")) return <p key={i} className="text-[#bbb] font-semibold mt-2">{line.slice(2, -2)}</p>;
                        if (line.startsWith("- ")) return <li key={i} className="text-[#777] text-[12px] ml-4">{line.slice(2)}</li>;
                        if (!line.trim()) return <br key={i} />;
                        return <p key={i} className="text-[#777] text-[12px] leading-relaxed">{line}</p>;
                      })}
                    </div>
                  </div>
                )}

                {activeTab === "claims" && (
                  <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden">
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11px]">
                        <thead>
                          <tr className="border-b border-[#1a1a1a]">
                            {["Paper","Subject","Predicate","Object","Confidence","Section"].map(h => (
                              <th key={h} className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider">{h}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {result.claims.map((c, i) => (
                            <tr key={i} className={`border-b border-[#111] hover:bg-[#111] transition-colors ${i % 2 === 0 ? "bg-[#0a0a0a]" : ""}`}>
                              <td className="px-4 py-2.5 mono text-[#444] text-[10px]">{c.paper_id.slice(0, 12)}</td>
                              <td className="px-4 py-2.5 text-[#22d3ee]">{c.subject}</td>
                              <td className="px-4 py-2.5 text-[#a78bfa]">{c.predicate}</td>
                              <td className="px-4 py-2.5 text-[#888] max-w-[200px] truncate">{c.object}</td>
                              <td className="px-4 py-2.5">
                                <span className="mono" style={{ color: c.confidence >= 0.8 ? "#4ade80" : c.confidence >= 0.6 ? "#fbbf24" : "#f87171" }}>
                                  {(c.confidence * 100).toFixed(0)}%
                                </span>
                              </td>
                              <td className="px-4 py-2.5"><Tag color="#555">{c.source_section}</Tag></td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {activeTab === "conflicts" && (
                  <div id="conflicts" className="space-y-2">
                    {result.conflicts.length === 0 && (
                      <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-6 text-center text-[#444] text-[12px] mono">
                        No conflicts detected — high consensus across papers.
                      </div>
                    )}
                    {result.conflicts.map((cr, i) => {
                      const open = openConflict === i;
                      return (
                        <div key={i} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden hover:border-[#252525] transition-colors">
                          <button
                            className="w-full px-5 py-4 flex items-start justify-between gap-4 text-left"
                            onClick={() => setOpenConflict(open ? null : i)}
                          >
                            <div className="flex items-start gap-3 flex-1 min-w-0">
                              <Tag color={CONFLICT_COLORS[cr.conflict_type]}>{cr.conflict_type.toUpperCase()}</Tag>
                              <div>
                                <p className="text-sm font-semibold text-[#ddd]">
                                  {cr.claim_a.subject} vs {cr.claim_b.subject}
                                </p>
                                <p className="text-[11px] mono mt-0.5" style={{ color: CONFLICT_COLORS[cr.conflict_type] }}>
                                  severity: {(cr.severity * 100).toFixed(0)}% · credibility-weighted: {(cr.credibility_weighted_score * 100).toFixed(0)}%
                                </p>
                              </div>
                            </div>
                            <span className="text-[#444] shrink-0 text-xl leading-none">{open ? "−" : "+"}</span>
                          </button>
                          {open && (
                            <div className="px-5 pb-5 border-t border-[#151515] pt-4 space-y-3">
                              <p className="text-[12px] text-[#666] leading-relaxed">{cr.explanation}</p>
                              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                                {[
                                  { label: "Claim A", claim: cr.claim_a, color: "#22d3ee" },
                                  { label: "Claim B", claim: cr.claim_b, color: "#f87171" },
                                ].map(({ label, claim, color }) => (
                                  <div key={label} className="bg-[#0a0a0a] border border-[#1a1a1a] rounded p-3">
                                    <p className="text-[10px] mono uppercase text-[#444] mb-2">{label} · {claim.paper_id.slice(0, 12)}</p>
                                    <p className="text-[12px]">
                                      <span style={{ color }}>{claim.subject}</span>
                                      {" "}<span className="text-[#a78bfa]">{claim.predicate}</span>
                                      {" "}<span className="text-[#888]">{claim.object}</span>
                                    </p>
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}

                {activeTab === "citations" && (
                  <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden">
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11px]">
                        <thead>
                          <tr className="border-b border-[#1a1a1a]">
                            {["Key","Title","Authors","Year","Source"].map(h => (
                              <th key={h} className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider">{h}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {result.citations.map((c, i) => {
                            const paper = result.papers.find(p => p.paper_id === c.paper_id);
                            return (
                              <tr key={i} className={`border-b border-[#111] hover:bg-[#111] transition-colors ${i % 2 === 0 ? "bg-[#0a0a0a]" : ""}`}>
                                <td className="px-4 py-2.5 mono text-[#22d3ee] text-[10px]">{c.citation_key}</td>
                                <td className="px-4 py-2.5 text-[#ddd] max-w-[250px]">
                                  <a href={c.url} target="_blank" rel="noopener noreferrer" className="hover:text-[#22d3ee] transition-colors">
                                    {c.title.slice(0, 60)}{c.title.length > 60 ? "…" : ""}
                                  </a>
                                </td>
                                <td className="px-4 py-2.5 text-[#666]">{c.authors.slice(0, 2).join(", ")}{c.authors.length > 2 ? " et al." : ""}</td>
                                <td className="px-4 py-2.5 mono text-[#888]">{c.year}</td>
                                <td className="px-4 py-2.5">
                                  <Tag color={SOURCE_COLORS[paper?.source ?? "arxiv"] ?? "#555"}>{paper?.source ?? "—"}</Tag>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </section>
            )}

            {/* ═══ PAPERS ═══ */}
            {result?.papers && result.papers.length > 0 && (
              <section>
                <SectionLabel>Retrieved Papers · {result.papers.length} total</SectionLabel>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                  {result.papers.slice(0, 12).map((paper, i) => (
                    <div key={i} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#252525] transition-all">
                      <div className="flex items-start justify-between mb-2">
                        <Tag color={SOURCE_COLORS[paper.source] ?? "#555"}>{paper.source}</Tag>
                        <span className="mono text-[10px] text-[#444]">{paper.year}</span>
                      </div>
                      <a href={paper.url} target="_blank" rel="noopener noreferrer"
                        className="text-sm font-semibold text-[#ddd] hover:text-[#22d3ee] transition-colors block mb-1">
                        {paper.title.slice(0, 80)}{paper.title.length > 80 ? "…" : ""}
                      </a>
                      <p className="text-[11px] text-[#555] mb-2">
                        {paper.authors.slice(0, 3).join(", ")}{paper.authors.length > 3 ? " et al." : ""}
                      </p>
                      <div className="flex gap-2">
                        {paper.citation_count > 0 && (
                          <span className="text-[10px] mono text-[#444]">↗ {paper.citation_count.toLocaleString()} citations</span>
                        )}
                        {paper.has_code && <Tag color="#4ade80">code</Tag>}
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* ═══ RESEARCH GAPS ═══ */}
            {result?.research_gaps && result.research_gaps.length > 0 && (
              <section id="gaps">
                <SectionLabel>Research Gaps · {result.research_gaps.length} identified</SectionLabel>
                <div className="space-y-2">
                  {result.research_gaps.map((gap, i) => (
                    <div key={i} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg px-5 py-4 hover:border-[#252525] transition-colors flex gap-4">
                      <span className="mono text-[#fbbf24] text-2xl font-bold opacity-30 shrink-0">
                        {String(i + 1).padStart(2, "0")}
                      </span>
                      <p className="text-[12px] text-[#888] leading-relaxed">{gap}</p>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* ═══ CONSENSUS ═══ */}
            {result?.consensus_scores && Object.keys(result.consensus_scores).length > 0 && (
              <section>
                <SectionLabel>Consensus Scores · per-claim assessment</SectionLabel>
                <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden">
                  <div className="overflow-x-auto">
                    <table className="w-full text-[11px]">
                      <thead>
                        <tr className="border-b border-[#1a1a1a]">
                          <th className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider">Claim</th>
                          <th className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider">Consensus</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(result.consensus_scores).slice(0, 20).map(([key, level], i) => (
                          <tr key={i} className={`border-b border-[#111] hover:bg-[#111] transition-colors ${i % 2 === 0 ? "bg-[#0a0a0a]" : ""}`}>
                            <td className="px-4 py-2.5 text-[#666] max-w-[400px] truncate">{key.replace(/\|/g, " → ")}</td>
                            <td className="px-4 py-2.5"><ConsensusChip level={level} /></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </section>
            )}

            {/* ═══ FOOTER ═══ */}
            <footer className="border-t border-[#141414] pt-6 pb-8 flex flex-col sm:flex-row items-center justify-between gap-3">
              <p className="text-[11px] mono text-[#333]">lit_review_agent · langgraph · nemotron · pgvector · fastapi · next.js 14</p>
              <div className="flex gap-4">
                {[["#submit","submit"],["#pipeline","pipeline"],["#results","results"],["#conflicts","conflicts"],["#gaps","gaps"]].map(([href, label]) => (
                  <a key={href} href={href} className="text-[11px] text-[#333] hover:text-[#22d3ee] mono transition-colors">↑ {label}</a>
                ))}
              </div>
            </footer>
          </>
    </div>
  );
}
