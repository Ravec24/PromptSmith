'use client';

import { useEffect, useState } from 'react';
import { ArrowRight, CheckCircle2, Circle, HelpCircle, Loader2, Zap } from 'lucide-react';
import type { AnswerItem, SessionResponse } from '@/types';
import { DIMENSION_META } from '@/types';

interface QuestionWorkshopProps {
  session: SessionResponse;
  loading: boolean;
  onSubmitAnswers: (answers: AnswerItem[], generateNow: boolean) => void;
}

const labelForDimension = (dim: string) =>
  DIMENSION_META.find((d) => d.key === dim)?.label ?? dim;

export function QuestionWorkshop({
  session,
  loading,
  onSubmitAnswers,
}: QuestionWorkshopProps) {
  const [drafts, setDrafts] = useState<Record<string, string>>({});

  useEffect(() => {
    setDrafts({});
  }, [session.round, session.session_id]);

  const buildAnswers = (): AnswerItem[] =>
    session.questions
      .map((q) => ({
        question_id: q.id,
        question: q.question,
        answer: (drafts[q.id] || '').trim(),
      }))
      .filter((item) => item.answer.length > 0);

  const handleContinue = (e: React.FormEvent) => {
    e.preventDefault();
    if (loading) return;
    onSubmitAnswers(buildAnswers(), false);
  };

  const handleGenerateNow = () => {
    if (loading) return;
    onSubmitAnswers(buildAnswers(), true);
  };

  // Live preview merging captured requirements with in-progress answers.
  const liveSpec: Record<string, string> = { ...session.requirements };
  for (const q of session.questions) {
    const val = (drafts[q.id] || '').trim();
    if (val) liveSpec[q.dimension] = val;
  }
  const liveFilled = DIMENSION_META.filter(({ key }) => Boolean(liveSpec[key]?.trim())).length;
  const livePercent = Math.round((liveFilled / DIMENSION_META.length) * 100);
  const hasAnyAnswer = Object.values(drafts).some((v) => v.trim().length > 0);

  return (
    <div className="mx-auto grid max-w-6xl grid-cols-1 gap-6 lg:grid-cols-3">
      {/* Left: Focused Q&A cards */}
      <form onSubmit={handleContinue} className="space-y-4 lg:col-span-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="mb-1 flex items-center gap-2 text-[11px] font-medium text-amber-400">
              <span>Round {session.round} of {session.max_rounds}</span>
              <span className="text-zinc-600">·</span>
              <span className="uppercase tracking-wider text-zinc-400">{session.style} preset</span>
            </div>
            <h2 className="text-xl font-semibold text-white">
              Quick clarifications to lock in your prompt
            </h2>
          </div>
          <span className="rounded-full border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-400">
            Click a chip or type freely
          </span>
        </div>

        {session.questions.map((q) => {
          const current = drafts[q.id] || '';
          return (
            <div
              key={q.id}
              className="rounded-2xl border border-zinc-800/90 bg-zinc-900/70 p-5 shadow-lg shadow-black/30 backdrop-blur"
            >
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="rounded-md border border-amber-500/25 bg-amber-500/10 px-2 py-0.5 text-[10.5px] font-semibold uppercase tracking-wide text-amber-300">
                  {labelForDimension(q.dimension)}
                </span>
                {current.trim() && (
                  <span className="inline-flex items-center gap-1 text-[11px] text-emerald-400">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Captured
                  </span>
                )}
              </div>

              <p className="text-[15px] font-medium leading-snug text-zinc-100">{q.question}</p>

              {q.why && (
                <p className="mt-1.5 flex items-start gap-1.5 text-xs text-zinc-500">
                  <HelpCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-zinc-600" />
                  <span>{q.why}</span>
                </p>
              )}

              {q.options.length > 0 && (
                <div className="mt-3.5 flex flex-wrap gap-2">
                  {q.options.map((opt) => {
                    const selected = current === opt;
                    return (
                      <button
                        key={opt}
                        type="button"
                        onClick={() =>
                          setDrafts((prev) => ({
                            ...prev,
                            [q.id]: selected ? '' : opt,
                          }))
                        }
                        className={`rounded-lg border px-3 py-1.5 text-left text-xs transition ${
                          selected
                            ? 'border-amber-400/70 bg-amber-400/15 text-amber-200 shadow-sm'
                            : 'border-zinc-800 bg-zinc-950/70 text-zinc-300 hover:border-zinc-700 hover:text-white'
                        }`}
                      >
                        {opt}
                      </button>
                    );
                  })}
                </div>
              )}

              <textarea
                rows={2}
                value={current}
                onChange={(e) => setDrafts((prev) => ({ ...prev, [q.id]: e.target.value }))}
                placeholder={q.placeholder}
                className="mt-3 w-full resize-none rounded-xl border border-zinc-800 bg-zinc-950/90 px-3.5 py-2.5 text-sm text-zinc-100 placeholder-zinc-500 outline-none transition focus:border-amber-500/60 focus:ring-2 focus:ring-amber-500/15"
              />
            </div>
          );
        })}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <button
            type="button"
            disabled={loading}
            onClick={handleGenerateNow}
            className="inline-flex items-center gap-2 rounded-xl border border-zinc-700/80 bg-zinc-900 px-4 py-2.5 text-sm font-medium text-zinc-200 transition hover:border-amber-500/50 hover:text-amber-200 disabled:opacity-50"
          >
            <Zap className="h-4 w-4 text-amber-400" />
            Generate Now
          </button>

          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-amber-400 px-5 py-2.5 text-sm font-semibold text-zinc-950 shadow-[0_0_24px_-6px_rgba(251,191,36,0.45)] transition hover:bg-amber-300 disabled:opacity-50"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Updating spec...
              </>
            ) : (
              <>
                {hasAnyAnswer ? 'Continue' : 'Skip Round'}
                <ArrowRight className="h-4 w-4" />
              </>
            )}
          </button>
        </div>
      </form>

      {/* Right: Sticky Live Spec Blueprint */}
      <aside className="space-y-4">
        <div className="sticky top-20 rounded-2xl border border-zinc-800/90 bg-zinc-900/60 p-4 backdrop-blur">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Live Blueprint
            </span>
            <span className="rounded-full bg-amber-500/15 px-2 py-0.5 font-mono text-xs font-semibold text-amber-300">
              {livePercent}%
            </span>
          </div>

          <div className="mb-4 h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
            <div
              className="h-full rounded-full bg-gradient-to-r from-amber-500 to-emerald-400 transition-all duration-300"
              style={{ width: `${Math.max(10, livePercent)}%` }}
            />
          </div>

          <div className="space-y-2.5">
            {DIMENSION_META.map(({ key, label }) => {
              const val = liveSpec[key]?.trim();
              const isDraft = session.questions.some(
                (q) => q.dimension === key && (drafts[q.id] || '').trim().length > 0,
              );
              return (
                <div
                  key={key}
                  className={`rounded-xl border p-2.5 transition ${
                    val
                      ? isDraft
                        ? 'border-amber-500/35 bg-amber-500/5'
                        : 'border-emerald-500/20 bg-emerald-500/5'
                      : 'border-zinc-800/70 bg-zinc-950/40'
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-[11px] font-medium">
                    {val ? (
                      <CheckCircle2
                        className={`h-3.5 w-3.5 ${
                          isDraft ? 'text-amber-400' : 'text-emerald-400'
                        }`}
                      />
                    ) : (
                      <Circle className="h-3 w-3 text-zinc-600" />
                    )}
                    <span className={val ? 'text-zinc-200' : 'text-zinc-500'}>{label}</span>
                  </div>
                  {val && (
                    <p className="mt-1 line-clamp-2 pl-5 text-[11px] leading-snug text-zinc-400">
                      {val}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </aside>
    </div>
  );
}
