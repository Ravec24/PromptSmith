'use client';

import { useState } from 'react';
import { ArrowRight, Code2, FileText, Loader2, SearchCode, Sparkles, TrendingUp } from 'lucide-react';
import { STYLE_PRESETS } from '@/types';
import type { HealthResponse, PromptStyle, ProviderChoice } from '@/types';

interface IdeaComposerProps {
  health: HealthResponse | null;
  loading: boolean;
  onOpenSettings: () => void;
  onSubmit: (payload: {
    idea: string;
    target_model: string;
    provider: ProviderChoice;
    style: PromptStyle;
  }) => void;
}

const TARGET_MODELS = [
  'General (Any LLM)',
  'Gemini 2.5 Pro / Flash',
  'Claude Sonnet / Opus',
  'ChatGPT / GPT-5',
  'Local Ollama',
];

const STARTERS = [
  {
    icon: Code2,
    tag: 'Engineering',
    text: 'Build a recipe app with Next.js and FastAPI for college students on a tight budget',
  },
  {
    icon: SearchCode,
    tag: 'Code Review',
    text: 'Review my pull requests for security bugs, edge cases, and maintainability',
  },
  {
    icon: FileText,
    tag: 'Writing',
    text: 'Write a sharp technical blog post introducing LangGraph workflows for beginners',
  },
  {
    icon: TrendingUp,
    tag: 'Reporting',
    text: 'Turn messy weekly team notes into a crisp executive report with risks and next steps',
  },
];

export function IdeaComposer({
  health,
  loading,
  onOpenSettings,
  onSubmit,
}: IdeaComposerProps) {
  const [idea, setIdea] = useState('');
  const [targetModel, setTargetModel] = useState(TARGET_MODELS[0]);
  const [provider, setProvider] = useState<ProviderChoice>('auto');
  const [style, setStyle] = useState<PromptStyle>('structured');

  const triggerSubmit = () => {
    if (idea.trim().length < 3 || loading) return;
    onSubmit({ idea: idea.trim(), target_model: targetModel, provider, style });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    triggerSubmit();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      triggerSubmit();
    }
  };

  const available = health?.available_providers ?? ['demo'];
  const isDemo = (provider === 'auto' ? health?.active_provider : provider) === 'demo';

  return (
    <div className="mx-auto flex max-w-4xl flex-col items-center">
      {/* Compact high-impact hero engineered to fit cleanly above the fold on 1280x800 */}
      <div className="mb-6 text-center">
        <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-zinc-800 bg-zinc-900/90 px-3 py-1 text-[11px] font-medium text-zinc-300 shadow-sm">
          <Sparkles className="h-3 w-3 text-amber-400" />
          <span>Asks smart questions · Scores prompt strength · Iterates live</span>
        </div>
        <h1 className="text-3xl font-semibold tracking-tight text-white sm:text-5xl">
          Turn vague ideas into{' '}
          <span className="bg-gradient-to-r from-amber-300 via-amber-400 to-orange-400 bg-clip-text text-transparent">
            engineered prompts
          </span>
        </h1>
        <p className="mx-auto mt-2.5 max-w-xl text-sm text-zinc-400 sm:text-[15px]">
          Drop a rough idea. PromptSmith asks tailored questions to close every blind spot,
          then builds a copy-ready, versioned prompt you can score and refine.
        </p>
      </div>

      {/* Main Composer Card */}
      <form
        onSubmit={handleSubmit}
        className="w-full rounded-2xl border border-zinc-800/90 bg-zinc-900/70 p-4 shadow-[0_24px_80px_-20px_rgba(0,0,0,0.85)] backdrop-blur-md sm:p-5"
      >
        <div className="relative">
          <textarea
            id="idea-input"
            rows={4}
            value={idea}
            onChange={(e) => setIdea(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Describe your idea in plain English — e.g. 'I want a prompt that audits my FastAPI backend for auth flaws, performance bottlenecks, and missing tests...'"
            className="w-full resize-none rounded-xl border border-zinc-800 bg-zinc-950/90 p-4 text-sm leading-relaxed text-zinc-100 placeholder-zinc-500 outline-none transition focus:border-amber-500/60 focus:ring-2 focus:ring-amber-500/15"
          />
          <span className="pointer-events-none absolute bottom-3 right-3 font-mono text-[10px] text-zinc-600">
            {idea.length > 0 ? `${idea.length} chars` : '⌘/Ctrl + Enter'}
          </span>
        </div>

        {/* Style Preset Selector */}
        <div className="mt-3.5">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              Output Blueprint
            </span>
            {isDemo && (
              <button
                type="button"
                onClick={onOpenSettings}
                className="text-[11px] text-amber-400/90 transition hover:text-amber-300"
              >
                Running smart local engine · Connect Gemini / Ollama →
              </button>
            )}
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
            {STYLE_PRESETS.map((preset) => {
              const active = style === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => setStyle(preset.id)}
                  className={`rounded-xl border px-2.5 py-2 text-left transition ${
                    active
                      ? 'border-amber-500/60 bg-amber-500/10 shadow-[inset_0_0_0_1px_rgba(245,158,11,0.18)]'
                      : 'border-zinc-800/90 bg-zinc-950/60 hover:border-zinc-700 hover:bg-zinc-900'
                  }`}
                >
                  <span
                    className={`block text-[11.5px] font-semibold ${
                      active ? 'text-amber-300' : 'text-zinc-200'
                    }`}
                  >
                    {preset.label}
                  </span>
                  <span className="block truncate text-[10px] text-zinc-500">{preset.hint}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Bottom controls bar */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-zinc-800/80 pt-3.5">
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Target Model"
              value={targetModel}
              onChange={(e) => setTargetModel(e.target.value)}
              className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-300 outline-none transition focus:border-amber-500/60"
            >
              {TARGET_MODELS.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>

            <select
              aria-label="Agent Engine"
              value={provider}
              onChange={(e) => setProvider(e.target.value as ProviderChoice)}
              className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-300 outline-none transition focus:border-amber-500/60"
            >
              <option value="auto">Auto ({health?.active_provider ?? 'demo'})</option>
              {available.includes('gemini') && <option value="gemini">Google Gemini</option>}
              {available.includes('ollama') && <option value="ollama">Ollama (Local)</option>}
              <option value="demo">Smart Local Engine</option>
            </select>
          </div>

          <button
            type="submit"
            disabled={idea.trim().length < 3 || loading}
            className="inline-flex items-center gap-2 rounded-xl bg-amber-400 px-5 py-2 text-sm font-semibold text-zinc-950 shadow-[0_0_24px_-4px_rgba(251,191,36,0.5)] transition hover:bg-amber-300 disabled:cursor-not-allowed disabled:opacity-45 disabled:shadow-none"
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

      {/* Starter cards — fit comfortably above the fold */}
      <div className="mt-5 grid w-full grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
        {STARTERS.map(({ icon: Icon, tag, text }) => (
          <button
            key={text}
            type="button"
            onClick={() => setIdea(text)}
            className="group rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-3 text-left transition hover:border-amber-500/40 hover:bg-zinc-900/90"
          >
            <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-500 group-hover:text-amber-400">
              <Icon className="h-3 w-3" />
              <span>{tag}</span>
            </div>
            <p className="line-clamp-2 text-[11.5px] leading-snug text-zinc-400 group-hover:text-zinc-200">
              {text}
            </p>
          </button>
        ))}
      </div>
    </div>
  );
}
