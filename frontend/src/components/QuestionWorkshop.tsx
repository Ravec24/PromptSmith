'use client';

import { useEffect, useState } from 'react';
import { ArrowRight, Loader2, Zap } from 'lucide-react';
import type { AnswerItem, SessionResponse } from '../types';
import { DIMENSION_META } from '../types';
import { CoverageBar } from './CoverageBar';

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

  const hasAnyAnswer = Object.values(drafts).some((v) => v.trim().length > 0);

  return (
    <div className="mx-auto max-w-3xl space-y-5">
      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/50 p-4">
        <p className="mb-1 text-xs font-medium uppercase tracking-wider text-slate-500">
          Your Idea
        </p>
        <p className="text-sm text-slate-200">{session.idea}</p>
      </div>

      <CoverageBar
        coverage={session.coverage}
        coveragePercent={session.coverage_percent}
        round={session.round}
        maxRounds={session.max_rounds}
      />

      <form onSubmit={handleContinue} className="space-y-4">
        <div className="flex items-baseline justify-between px-1">
          <h2 className="text-lg font-semibold text-white">
            A few quick questions to sharpen your prompt
          </h2>
          <span className="text-xs text-slate-500">Pick a chip or write your own</span>
        </div>

        {session.questions.map((q) => {
          const current = drafts[q.id] || '';
          return (
            <div
              key={q.id}
              className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5 shadow-lg shadow-black/20"
            >
              <div className="mb-2 flex items-center gap-2">
                <span className="rounded-md bg-indigo-500/15 px-2 py-0.5 text-[11px] font-medium text-indigo-300">
                  {labelForDimension(q.dimension)}
                </span>
              </div>
              <p className="mb-3 text-sm font-medium text-slate-100">{q.question}</p>

              {q.options.length > 0 && (
                <div className="mb-3 flex flex-wrap gap-2">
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
                            ? 'border-amber-400/70 bg-amber-500/15 text-amber-200'
                            : 'border-slate-700/80 bg-slate-950/60 text-slate-300 hover:border-slate-600 hover:text-white'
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
                className="w-full resize-none rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none transition focus:border-amber-500/60 focus:ring-2 focus:ring-amber-500/20"
              />
            </div>
          );
        })}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
          <button
            type="button"
            disabled={loading}
            onClick={handleGenerateNow}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm font-medium text-slate-200 transition hover:border-amber-500/50 hover:text-amber-200 disabled:opacity-50"
          >
            <Zap className="h-4 w-4 text-amber-400" />
            Generate Now
          </button>

          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-amber-500 px-5 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-amber-500/20 transition hover:bg-amber-400 disabled:opacity-50"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Processing...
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
    </div>
  );
}
