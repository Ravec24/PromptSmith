'use client';

import { useState } from 'react';
import { ArrowRight, Sparkles, Loader2 } from 'lucide-react';
import type { HealthResponse, ProviderChoice } from '../types';

interface IdeaComposerProps {
  health: HealthResponse | null;
  loading: boolean;
  onSubmit: (payload: {
    idea: string;
    target_model: string;
    provider: ProviderChoice;
  }) => void;
}

const TARGET_MODELS = [
  'General (Any LLM)',
  'Gemini 2.5 Pro / Flash',
  'Claude',
  'ChatGPT / GPT',
  'Local Ollama',
];

const STARTERS = [
  'Build a Python FastAPI backend for tracking daily habits with reminders',
  'Write a technical blog post introducing LangGraph state machines for beginners',
  'Create a concise weekly executive status report template from raw bullet notes',
];

export function IdeaComposer({ health, loading, onSubmit }: IdeaComposerProps) {
  const [idea, setIdea] = useState('');
  const [targetModel, setTargetModel] = useState(TARGET_MODELS[0]);
  const [provider, setProvider] = useState<ProviderChoice>('auto');

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (idea.trim().length < 3 || loading) return;
    onSubmit({ idea: idea.trim(), target_model: targetModel, provider });
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      if (idea.trim().length >= 3 && !loading) {
        onSubmit({ idea: idea.trim(), target_model: targetModel, provider });
      }
    }
  };

  const available = health?.available_providers ?? ['demo'];

  return (
    <div className="mx-auto max-w-3xl">
      <div className="mb-8 text-center">
        <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-amber-500/20 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-300">
          <Sparkles className="h-3.5 w-3.5" />
          Iterative Prompt Engineering
        </div>
        <h1 className="mb-3 text-4xl font-semibold tracking-tight text-white sm:text-5xl">
          Turn rough ideas into{' '}
          <span className="bg-gradient-to-r from-amber-300 via-amber-400 to-orange-400 bg-clip-text text-transparent">
            sharp prompts
          </span>
        </h1>
        <p className="mx-auto max-w-xl text-base text-slate-400">
          Describe what you want to achieve. PromptSmith asks a few focused clarifying
          questions, tracks requirement coverage, and crafts a ready-to-use prompt.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5 shadow-2xl shadow-black/40 backdrop-blur sm:p-6"
      >
        <label htmlFor="idea-input" className="mb-2 block text-sm font-medium text-slate-200">
          What&apos;s your idea?
        </label>
        <textarea
          id="idea-input"
          rows={5}
          value={idea}
          onChange={(e) => setIdea(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Example: I want a prompt that reviews my pull requests for security bugs, edge cases, and readability, and gives prioritized feedback..."
          className="w-full resize-none rounded-xl border border-slate-700/80 bg-slate-950/80 p-4 text-sm text-slate-100 placeholder-slate-500 outline-none transition focus:border-amber-500/60 focus:ring-2 focus:ring-amber-500/20"
        />

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div>
            <label htmlFor="target-model" className="mb-1 block text-xs font-medium text-slate-400">
              Target Model
            </label>
            <select
              id="target-model"
              value={targetModel}
              onChange={(e) => setTargetModel(e.target.value)}
              className="w-full rounded-lg border border-slate-700/80 bg-slate-950/80 px-3 py-2 text-sm text-slate-200 outline-none transition focus:border-amber-500/60"
            >
              {TARGET_MODELS.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="provider-select" className="mb-1 block text-xs font-medium text-slate-400">
              Agent Engine
            </label>
            <select
              id="provider-select"
              value={provider}
              onChange={(e) => setProvider(e.target.value as ProviderChoice)}
              className="w-full rounded-lg border border-slate-700/80 bg-slate-950/80 px-3 py-2 text-sm text-slate-200 outline-none transition focus:border-amber-500/60"
            >
              <option value="auto">
                Auto ({health?.active_provider ?? 'demo'})
              </option>
              {available.includes('gemini') && <option value="gemini">Google Gemini</option>}
              {available.includes('ollama') && <option value="ollama">Ollama (Local)</option>}
              <option value="demo">Demo Mode (Local Heuristic)</option>
            </select>
          </div>
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
          <span className="text-xs text-slate-500">
            Tip: press <kbd className="rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">Ctrl</kbd> + <kbd className="rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">Enter</kbd> to start
          </span>
          <button
            type="submit"
            disabled={idea.trim().length < 3 || loading}
            className="inline-flex items-center gap-2 rounded-xl bg-amber-500 px-5 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-amber-500/20 transition hover:bg-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Analyzing...
              </>
            ) : (
              <>
                Start Refining
                <ArrowRight className="h-4 w-4" />
              </>
            )}
          </button>
        </div>
      </form>

      <div className="mt-6">
        <p className="mb-2.5 text-center text-xs font-medium uppercase tracking-wider text-slate-500">
          Or try an example
        </p>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          {STARTERS.map((example) => (
            <button
              key={example}
              type="button"
              onClick={() => setIdea(example)}
              className="rounded-xl border border-slate-800/80 bg-slate-900/50 p-3 text-left text-xs text-slate-400 transition hover:border-amber-500/40 hover:bg-slate-900 hover:text-slate-200"
            >
              {example}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
