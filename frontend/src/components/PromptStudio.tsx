'use client';

import { useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Loader2,
  Plus,
  Wand2,
} from 'lucide-react';
import type { SessionResponse } from '../types';
import { CoverageBar } from './CoverageBar';

interface PromptStudioProps {
  session: SessionResponse;
  loading: boolean;
  onRefine: (instruction: string) => void;
  onReset: () => void;
}

const SECTION_LABELS: Record<string, string> = {
  role: 'Role & Persona',
  task: 'Task / Goal',
  context: 'Context & Inputs',
  format: 'Output Format',
  constraints: 'Constraints & Rules',
  tone: 'Tone & Style',
};

export function PromptStudio({
  session,
  loading,
  onRefine,
  onReset,
}: PromptStudioProps) {
  const [copied, setCopied] = useState(false);
  const [view, setView] = useState<'full' | 'sections'>('full');
  const [instruction, setInstruction] = useState('');
  const [showTranscript, setShowTranscript] = useState(false);

  const promptText = session.final_prompt || '';

  const handleCopy = async () => {
    await navigator.clipboard.writeText(promptText);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    const blob = new Blob([promptText], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `promptsmith-${session.session_id}-v${session.version}.md`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleRefineSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (instruction.trim().length < 2 || loading) return;
    onRefine(instruction.trim());
    setInstruction('');
  };

  const sectionEntries = Object.entries(session.sections || {}).filter(([, val]) => val?.trim());

  return (
    <div className="mx-auto max-w-4xl space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="mb-1 flex items-center gap-2">
            <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
              Ready to use
            </span>
            <span className="rounded-full bg-slate-800 px-2.5 py-0.5 font-mono text-xs text-slate-300">
              v{session.version}
            </span>
            <span className="text-xs text-slate-500">Target: {session.target_model}</span>
          </div>
          <h2 className="text-2xl font-semibold text-white">Your Engineered Prompt</h2>
        </div>

        <button
          type="button"
          onClick={onReset}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-amber-500/50 hover:text-amber-200"
        >
          <Plus className="h-3.5 w-3.5" />
          New Idea
        </button>
      </div>

      <CoverageBar
        coverage={session.coverage}
        coveragePercent={session.coverage_percent}
        round={session.round}
        maxRounds={session.max_rounds}
        complete
      />

      <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/80 shadow-2xl shadow-black/40">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-4 py-3">
          <div className="inline-flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setView('full')}
              className={`rounded-md px-3 py-1 font-medium transition ${
                view === 'full' ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Full Prompt
            </button>
            <button
              type="button"
              onClick={() => setView('sections')}
              disabled={sectionEntries.length === 0}
              className={`rounded-md px-3 py-1 font-medium transition disabled:opacity-40 ${
                view === 'sections'
                  ? 'bg-slate-800 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              By Section
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleDownload}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-950/80 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-slate-600 hover:text-white"
            >
              <Download className="h-3.5 w-3.5" />
              Download .md
            </button>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-amber-400"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  Copy Prompt
                </>
              )}
            </button>
          </div>
        </div>

        <div className="p-5">
          {view === 'full' ? (
            <pre className="max-h-[34rem] overflow-auto whitespace-pre-wrap break-words rounded-xl border border-slate-800/80 bg-slate-950 p-4 text-[13px] leading-relaxed text-slate-200">
              {promptText}
            </pre>
          ) : (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {sectionEntries.map(([key, value]) => (
                <div
                  key={key}
                  className="rounded-xl border border-slate-800/80 bg-slate-950/80 p-4"
                >
                  <p className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-amber-300">
                    {SECTION_LABELS[key] ?? key}
                  </p>
                  <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-300">
                    {value}
                  </p>
                </div>
              ))}
            </div>
          )}

          {session.rationale && (
            <p className="mt-3 text-xs text-slate-400">
              <span className="font-medium text-slate-300">Design note:</span> {session.rationale}
            </p>
          )}
        </div>
      </div>

      <form
        onSubmit={handleRefineSubmit}
        className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4"
      >
        <label htmlFor="refine-input" className="mb-2 block text-xs font-medium text-slate-300">
          Want to iterate further?
        </label>
        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            id="refine-input"
            type="text"
            value={instruction}
            onChange={(e) => setInstruction(e.target.value)}
            placeholder="e.g., Add two few-shot examples, make output strict JSON, tighten word limit..."
            className="flex-1 rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none transition focus:border-amber-500/60 focus:ring-2 focus:ring-amber-500/20"
          />
          <button
            type="submit"
            disabled={instruction.trim().length < 2 || loading}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-500 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-400 disabled:opacity-50"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Refining...
              </>
            ) : (
              <>
                <Wand2 className="h-4 w-4" />
                Refine
              </>
            )}
          </button>
        </div>
      </form>

      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/50">
        <button
          type="button"
          onClick={() => setShowTranscript((prev) => !prev)}
          className="flex w-full items-center justify-between px-4 py-3 text-left text-xs font-medium text-slate-300 hover:text-white"
        >
          <span>Session Transcript ({session.history.length} steps)</span>
          {showTranscript ? (
            <ChevronUp className="h-4 w-4 text-slate-500" />
          ) : (
            <ChevronDown className="h-4 w-4 text-slate-500" />
          )}
        </button>
        {showTranscript && (
          <div className="space-y-2 border-t border-slate-800/80 p-4">
            {session.history.map((entry, idx) => (
              <div
                key={`${idx}-${entry.round}`}
                className="rounded-lg border border-slate-800/60 bg-slate-950/60 px-3 py-2 text-xs"
              >
                <span className="mr-2 font-semibold uppercase tracking-wide text-slate-500">
                  {entry.role === 'user' ? 'You' : 'PromptSmith'} · R{entry.round}
                </span>
                <span className="whitespace-pre-wrap text-slate-300">{entry.content}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
