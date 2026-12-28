'use client';

import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Circle,
  Copy,
  Download,
  FileJson,
  Info,
  Loader2,
  Pencil,
  Plus,
  Save,
  ShieldAlert,
  Sparkles,
  Wand2,
} from 'lucide-react';
import type { PromptVersion, SessionResponse } from '@/types';

interface PromptStudioProps {
  session: SessionResponse;
  loading: boolean;
  onRefine: (instruction: string) => void;
  onSaveEdit: (text: string) => void;
  onReset: () => void;
}

const SECTION_LABELS: Record<string, string> = {
  role: 'Role & Persona',
  task: 'Objective',
  context: 'Context & Inputs',
  instructions: 'Instructions',
  format: 'Output Contract',
  constraints: 'Constraints & Guardrails',
  tone: 'Tone & Style',
  examples: 'Isolated Few-Shot Examples',
};

const QUICK_REFINES = [
  'Add few-shot examples',
  'Positive framing',
  'Output as strict JSON',
  'Make stricter with edge cases',
  'Shorten by 40%',
  'Add step-by-step reasoning',
];

type StudioTab = 'full' | 'split' | 'sections' | 'eval' | 'api';

export function PromptStudio({
  session,
  loading,
  onRefine,
  onSaveEdit,
  onReset,
}: PromptStudioProps) {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [view, setView] = useState<StudioTab>('full');
  const [editing, setEditing] = useState(false);
  const [draftPrompt, setDraftPrompt] = useState(session.final_prompt || '');
  const [selectedVersion, setSelectedVersion] = useState<number>(session.version);
  const [instruction, setInstruction] = useState('');
  const [showTranscript, setShowTranscript] = useState(false);

  useEffect(() => {
    setSelectedVersion(session.version);
    setDraftPrompt(session.final_prompt || '');
    setEditing(false);
  }, [session.version, session.final_prompt, session.session_id]);

  const activeSnap: PromptVersion | undefined = session.versions.find(
    (v) => v.version === selectedVersion,
  );
  const promptText = activeSnap?.final_prompt ?? session.final_prompt ?? '';
  const systemText = activeSnap?.system_prompt ?? session.system_prompt ?? '';
  const userText = activeSnap?.user_template ?? session.user_template ?? '';
  const sections = activeSnap?.sections ?? session.sections ?? {};
  const rationale = activeSnap?.rationale ?? session.rationale ?? '';

  const copyText = async (key: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1600);
  };

  const downloadFile = (content: string, ext: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `promptsmith-${session.session_id}-v${selectedVersion}.${ext}`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleRefineSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (instruction.trim().length < 2 || loading) return;
    onRefine(instruction.trim());
    setInstruction('');
  };

  const handleSave = () => {
    if (draftPrompt.trim().length < 5 || loading) return;
    onSaveEdit(draftPrompt.trim());
    setEditing(false);
  };

  const quality = session.quality;
  const lintFindings = session.lint_findings || [];
  const cfg = session.model_config_hint;
  const sectionEntries = Object.entries(sections).filter(([, val]) => val?.trim());

  const gradeColor =
    quality && quality.score >= 85
      ? 'text-emerald-300 border-emerald-500/30 bg-emerald-500/10'
      : quality && quality.score >= 70
        ? 'text-amber-300 border-amber-500/30 bg-amber-500/10'
        : 'text-orange-300 border-orange-500/30 bg-orange-500/10';

  return (
    <div className="mx-auto grid max-w-6xl grid-cols-1 gap-6 lg:grid-cols-3">
      {/* Left: Main Prompt Workspace */}
      <div className="space-y-4 lg:col-span-2">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="mb-1 flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
                <Sparkles className="h-3 w-3" />
                {session.framework}
              </span>
              <span className="text-xs text-zinc-500">
                {session.target_model}
                {cfg ? ` · ~${cfg.estimated_tokens} tok` : ''}
              </span>
            </div>
            <h2 className="text-2xl font-semibold tracking-tight text-white">
              Prompt Studio
            </h2>
          </div>

          {session.versions.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              {session.versions.map((v) => {
                const active = v.version === selectedVersion;
                return (
                  <button
                    key={v.version}
                    type="button"
                    onClick={() => {
                      setSelectedVersion(v.version);
                      setEditing(false);
                    }}
                    title={v.instruction}
                    className={`rounded-lg border px-2.5 py-1 font-mono text-[11px] transition ${
                      active
                        ? 'border-amber-500/60 bg-amber-500/15 text-amber-300'
                        : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                    }`}
                  >
                    v{v.version}
                    <span className="ml-1 text-[10px] opacity-70">{v.quality_score}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Studio Tabs Card */}
        <div className="overflow-hidden rounded-2xl border border-zinc-800/90 bg-zinc-900/75 shadow-2xl shadow-black/50 backdrop-blur">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-3.5 py-2.5">
            <div className="inline-flex flex-wrap rounded-lg border border-zinc-800 bg-zinc-950 p-0.5 text-[11.5px]">
              {(
                [
                  ['full', 'Full'],
                  ['split', 'System / User'],
                  ['sections', 'Sections'],
                  ['eval', 'Eval & Rubric'],
                  ['api', 'API & Schema'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => {
                    setView(key);
                    setEditing(false);
                  }}
                  className={`rounded-md px-2.5 py-1 font-medium transition ${
                    view === key
                      ? 'bg-zinc-800 text-white'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {view === 'full' && !editing && (
                <button
                  type="button"
                  onClick={() => {
                    setDraftPrompt(promptText);
                    setEditing(true);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-300 transition hover:border-zinc-700 hover:text-white"
                >
                  <Pencil className="h-3 w-3" />
                  Edit
                </button>
              )}

              <button
                type="button"
                onClick={() => downloadFile(promptText, 'md', 'text/markdown;charset=utf-8')}
                className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-300 transition hover:border-zinc-700 hover:text-white"
              >
                <Download className="h-3 w-3" />
                .md
              </button>

              <button
                type="button"
                onClick={() =>
                  downloadFile(
                    JSON.stringify(
                      {
                        idea: session.idea,
                        target_model: session.target_model,
                        framework: session.framework,
                        version: selectedVersion,
                        model_config: cfg,
                        system_prompt: systemText,
                        user_template: userText,
                        final_prompt: promptText,
                        eval_cases: session.eval_cases,
                        eval_rubric: session.eval_rubric,
                      },
                      null,
                      2,
                    ),
                    'json',
                    'application/json',
                  )
                }
                className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-300 transition hover:border-zinc-700 hover:text-white"
              >
                <FileJson className="h-3 w-3" />
                .json
              </button>

              <button
                type="button"
                onClick={() => copyText('full', promptText)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-400 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-amber-300"
              >
                {copiedKey === 'full' ? (
                  <>
                    <Check className="h-3.5 w-3.5" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    Copy
                  </>
                )}
              </button>
            </div>
          </div>

          <div className="p-4">
            {view === 'full' && editing ? (
              <div className="space-y-3">
                <textarea
                  rows={16}
                  value={draftPrompt}
                  onChange={(e) => setDraftPrompt(e.target.value)}
                  className="w-full rounded-xl border border-amber-500/40 bg-zinc-950 p-4 font-mono text-[12.5px] leading-relaxed text-zinc-100 outline-none focus:ring-2 focus:ring-amber-500/20"
                />
                <div className="flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setEditing(false)}
                    className="rounded-lg border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:text-white"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={handleSave}
                    disabled={loading}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-amber-400 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-300"
                  >
                    <Save className="h-3.5 w-3.5" />
                    Save as v{session.version + 1}
                  </button>
                </div>
              </div>
            ) : view === 'full' ? (
              <pre className="max-h-[28rem] overflow-auto whitespace-pre-wrap break-words rounded-xl border border-zinc-800/80 bg-zinc-950 p-4 text-[12.5px] leading-relaxed text-zinc-200">
                {promptText}
              </pre>
            ) : view === 'split' ? (
              <div className="space-y-3">
                <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3.5">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-amber-300">
                      System Prompt
                    </span>
                    <button
                      type="button"
                      onClick={() => copyText('sys', systemText)}
                      className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-white"
                    >
                      {copiedKey === 'sys' ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                      {copiedKey === 'sys' ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                  <pre className="max-h-60 overflow-auto whitespace-pre-wrap text-[12px] leading-relaxed text-zinc-300">
                    {systemText}
                  </pre>
                </div>
                <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3.5">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-emerald-300">
                      User Prompt Template
                    </span>
                    <button
                      type="button"
                      onClick={() => copyText('usr', userText)}
                      className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-white"
                    >
                      {copiedKey === 'usr' ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                      {copiedKey === 'usr' ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                  <pre className="whitespace-pre-wrap text-[12px] leading-relaxed text-zinc-300">
                    {userText}
                  </pre>
                </div>
              </div>
            ) : view === 'sections' ? (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {sectionEntries.map(([key, value]) => (
                  <div
                    key={key}
                    className="rounded-xl border border-zinc-800/80 bg-zinc-950/90 p-3.5"
                  >
                    <p className="mb-1.5 text-[10.5px] font-semibold uppercase tracking-wider text-amber-300">
                      {SECTION_LABELS[key] ?? key}
                    </p>
                    <p className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-300">
                      {value}
                    </p>
                  </div>
                ))}
              </div>
            ) : view === 'eval' ? (
              <div className="space-y-4">
                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    Generated Test Cases (3)
                  </h3>
                  <div className="space-y-2">
                    {session.eval_cases.map((tc) => (
                      <div
                        key={tc.id}
                        className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3"
                      >
                        <span className="mb-1 inline-block rounded bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase text-amber-300">
                          {tc.kind}
                        </span>
                        <p className="text-xs text-zinc-200">
                          <span className="font-medium text-zinc-400">Input: </span>
                          {tc.sample_input}
                        </p>
                        <p className="mt-1 text-xs text-emerald-300/90">
                          <span className="font-medium text-zinc-400">Expected: </span>
                          {tc.expected_behavior}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    Grading Rubric (LLM-as-a-Judge Ready)
                  </h3>
                  <div className="overflow-hidden rounded-xl border border-zinc-800">
                    {session.eval_rubric.map((row, idx) => (
                      <div
                        key={row.criterion}
                        className={`flex items-start justify-between gap-3 bg-zinc-950/70 px-3 py-2 text-xs ${
                          idx > 0 ? 'border-t border-zinc-800/70' : ''
                        }`}
                      >
                        <div>
                          <p className="font-medium text-zinc-200">{row.criterion}</p>
                          <p className="text-[11px] text-zinc-500">{row.pass_bar}</p>
                        </div>
                        <span className="shrink-0 rounded bg-zinc-800 px-2 py-0.5 font-mono text-[10.5px] text-zinc-300">
                          {row.weight}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                {cfg && (
                  <>
                    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                      {[
                        ['Temperature', String(cfg.temperature)],
                        ['Reasoning', cfg.reasoning_effort],
                        ['Max Tokens', String(cfg.max_tokens_hint)],
                        ['Est. Prompt', `~${cfg.estimated_tokens}`],
                      ].map(([label, val]) => (
                        <div
                          key={label}
                          className="rounded-xl border border-zinc-800 bg-zinc-950/80 p-3"
                        >
                          <p className="text-[10px] uppercase tracking-wider text-zinc-500">
                            {label}
                          </p>
                          <p className="mt-1 font-mono text-sm font-semibold text-white">
                            {val}
                          </p>
                        </div>
                      ))}
                    </div>

                    <p className="rounded-xl border border-amber-500/20 bg-amber-500/5 px-3.5 py-2.5 text-xs text-amber-200/90">
                      {cfg.optimization_note}
                    </p>

                    <div>
                      <div className="mb-1.5 flex items-center justify-between">
                        <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                          Structured Output Schema ({cfg.model_family})
                        </span>
                        <button
                          type="button"
                          onClick={() => copyText('schema', cfg.schema_stub)}
                          className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-white"
                        >
                          {copiedKey === 'schema' ? (
                            <Check className="h-3 w-3 text-emerald-400" />
                          ) : (
                            <Copy className="h-3 w-3" />
                          )}
                          {copiedKey === 'schema' ? 'Copied' : 'Copy Schema'}
                        </button>
                      </div>
                      <pre className="max-h-64 overflow-auto rounded-xl border border-zinc-800 bg-zinc-950 p-3.5 text-[11.5px] leading-relaxed text-zinc-300">
                        {cfg.schema_stub}
                      </pre>
                    </div>
                  </>
                )}
              </div>
            )}

            {rationale && (
              <p className="mt-3 text-[11.5px] text-zinc-500">
                <span className="font-medium text-zinc-300">Note:</span> {rationale}
              </p>
            )}
          </div>
        </div>

        {/* Refine Bar + Quick-Refine Chips */}
        <div className="rounded-2xl border border-zinc-800/90 bg-zinc-900/70 p-4 backdrop-blur">
          <div className="mb-2.5 flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-[11px] font-medium text-zinc-500">Quick refine:</span>
            {QUICK_REFINES.map((chip) => (
              <button
                key={chip}
                type="button"
                disabled={loading}
                onClick={() => onRefine(chip)}
                className="rounded-full border border-zinc-800 bg-zinc-950/80 px-2.5 py-1 text-[11px] text-zinc-300 transition hover:border-amber-500/50 hover:text-amber-200 disabled:opacity-40"
              >
                {chip}
              </button>
            ))}
          </div>
          <form onSubmit={handleRefineSubmit} className="flex flex-col gap-2 sm:flex-row">
            <input
              id="refine-input"
              type="text"
              value={instruction}
              onChange={(e) => setInstruction(e.target.value)}
              placeholder="Or type a custom refinement (e.g., focus on SQL injection edge cases)..."
              className="flex-1 rounded-xl border border-zinc-800 bg-zinc-950 px-3.5 py-2 text-sm text-zinc-100 placeholder-zinc-500 outline-none transition focus:border-amber-500/60 focus:ring-2 focus:ring-amber-500/15"
            />
            <button
              type="submit"
              disabled={instruction.trim().length < 2 || loading}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-zinc-100 px-4 py-2 text-sm font-semibold text-zinc-950 transition hover:bg-white disabled:opacity-45"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Refining
                </>
              ) : (
                <>
                  <Wand2 className="h-4 w-4" />
                  Refine
                </>
              )}
            </button>
          </form>
        </div>
      </div>

      {/* Right: Prompt Strength + Linter + Transcript */}
      <aside className="space-y-4">
        {quality && (
          <div className="rounded-2xl border border-zinc-800/90 bg-zinc-900/70 p-4 backdrop-blur">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                  Prompt Strength
                </p>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="text-3xl font-bold tracking-tight text-white">
                    {quality.score}
                  </span>
                  <span className="text-xs text-zinc-500">/ 100</span>
                </div>
              </div>
              <span
                className={`rounded-xl border px-3 py-1.5 font-mono text-lg font-bold ${gradeColor}`}
              >
                {quality.grade}
              </span>
            </div>

            <div className="mb-3.5 h-2 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-amber-500 via-amber-400 to-emerald-400 transition-all duration-500"
                style={{ width: `${quality.score}%` }}
              />
            </div>

            <div className="space-y-1.5">
              {quality.checks.map((check) => (
                <div
                  key={check.id}
                  className="rounded-lg border border-zinc-800/70 bg-zinc-950/60 px-2.5 py-1.5"
                >
                  <div className="flex items-center gap-2 text-[11.5px] font-medium">
                    {check.passed ? (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                    ) : (
                      <Circle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                    )}
                    <span className={check.passed ? 'text-zinc-200' : 'text-amber-200'}>
                      {check.label}
                    </span>
                  </div>
                  {!check.passed && (
                    <p className="mt-0.5 pl-5 text-[10.5px] text-zinc-500">{check.tip}</p>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Static Prompt Linter Panel */}
        <div className="rounded-2xl border border-zinc-800/90 bg-zinc-900/70 p-4 backdrop-blur">
          <div className="mb-2.5 flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              Prompt Linter ({lintFindings.length})
            </span>
            {lintFindings.length > 0 && (
              <button
                type="button"
                disabled={loading}
                onClick={() => onRefine('auto-fix lint warnings')}
                className="rounded-lg bg-amber-400/15 px-2 py-0.5 text-[10.5px] font-semibold text-amber-300 transition hover:bg-amber-400/25 disabled:opacity-40"
              >
                Auto-Fix
              </button>
            )}
          </div>
          {lintFindings.length === 0 ? (
            <p className="flex items-center gap-1.5 text-xs text-emerald-400">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Zero structural issues detected.
            </p>
          ) : (
            <div className="space-y-2">
              {lintFindings.map((f) => {
                const Icon =
                  f.severity === 'error'
                    ? ShieldAlert
                    : f.severity === 'warning'
                      ? AlertTriangle
                      : Info;
                const color =
                  f.severity === 'error'
                    ? 'text-rose-400'
                    : f.severity === 'warning'
                      ? 'text-amber-400'
                      : 'text-sky-400';
                return (
                  <div
                    key={f.id}
                    className="rounded-lg border border-zinc-800/80 bg-zinc-950/70 p-2.5 text-[11px]"
                  >
                    <div className="flex items-start gap-1.5 font-medium text-zinc-200">
                      <Icon className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${color}`} />
                      <span>{f.title}</span>
                    </div>
                    <p className="mt-1 pl-5 text-[10.5px] text-zinc-500">{f.fix}</p>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-zinc-800/90 bg-zinc-900/60">
          <button
            type="button"
            onClick={() => setShowTranscript((prev) => !prev)}
            className="flex w-full items-center justify-between px-4 py-3 text-left text-xs font-medium text-zinc-300 hover:text-white"
          >
            <span>Transcript ({session.history.length})</span>
            {showTranscript ? (
              <ChevronUp className="h-4 w-4 text-zinc-500" />
            ) : (
              <ChevronDown className="h-4 w-4 text-zinc-500" />
            )}
          </button>
          {showTranscript && (
            <div className="max-h-56 space-y-2 overflow-y-auto border-t border-zinc-800 p-3">
              {session.history.map((entry, idx) => (
                <div
                  key={`${idx}-${entry.round}`}
                  className="rounded-lg border border-zinc-800/60 bg-zinc-950/70 px-2.5 py-2 text-[11px]"
                >
                  <span className="mr-1.5 font-mono text-[10px] uppercase text-zinc-500">
                    {entry.role === 'user' ? 'You' : 'AI'}·R{entry.round}
                  </span>
                  <span className="whitespace-pre-wrap text-zinc-300">{entry.content}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onReset}
          className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-zinc-800 bg-zinc-900/60 px-4 py-2.5 text-xs font-medium text-zinc-300 transition hover:border-amber-500/40 hover:text-amber-200"
        >
          <Plus className="h-3.5 w-3.5" />
          Start Another Idea
        </button>
      </aside>
    </div>
  );
}
