'use client';

import { CheckCircle2, Circle } from 'lucide-react';
import { DIMENSION_META } from '../types';

interface CoverageBarProps {
  coverage: Record<string, boolean>;
  coveragePercent: number;
  round: number;
  maxRounds: number;
  complete?: boolean;
}

export function CoverageBar({
  coverage,
  coveragePercent,
  round,
  maxRounds,
  complete = false,
}: CoverageBarProps) {
  return (
    <div className="rounded-2xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2 font-medium text-slate-300">
          <span>Requirement Coverage</span>
          <span className="rounded-full bg-amber-500/15 px-2 py-0.5 font-mono text-amber-300">
            {coveragePercent}%
          </span>
        </div>
        <span className="text-slate-400">
          {complete ? 'Specification locked' : `Round ${round} of ${maxRounds}`}
        </span>
      </div>

      <div className="mb-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className="h-full rounded-full bg-gradient-to-r from-amber-500 to-emerald-400 transition-all duration-500"
          style={{ width: `${Math.max(8, coveragePercent)}%` }}
        />
      </div>

      <div className="flex flex-wrap gap-2">
        {DIMENSION_META.map(({ key, label }) => {
          const filled = Boolean(coverage[key]);
          return (
            <span
              key={key}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition ${
                filled
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : 'border-slate-800 bg-slate-950/60 text-slate-500'
              }`}
            >
              {filled ? (
                <CheckCircle2 className="h-3.5 w-3.5" />
              ) : (
                <Circle className="h-3 w-3" />
              )}
              {label}
            </span>
          );
        })}
      </div>
    </div>
  );
}
