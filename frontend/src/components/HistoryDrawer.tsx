'use client';

import { Clock, X } from 'lucide-react';
import type { SessionSummary } from '../types';

interface HistoryDrawerProps {
  open: boolean;
  sessions: SessionSummary[];
  activeSessionId?: string;
  onClose: () => void;
  onSelect: (sessionId: string) => void;
}

export function HistoryDrawer({
  open,
  sessions,
  activeSessionId,
  onClose,
  onSelect,
}: HistoryDrawerProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs">
      <div className="flex h-full w-full max-w-sm flex-col border-l border-slate-800 bg-slate-950 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Clock className="h-4 w-4 text-amber-400" />
            Recent Sessions
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-white"
            aria-label="Close history"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-2 overflow-y-auto p-3">
          {sessions.length === 0 ? (
            <p className="py-12 text-center text-xs text-slate-500">
              No saved sessions yet. Start with an idea to see it here.
            </p>
          ) : (
            sessions.map((item) => (
              <button
                key={item.session_id}
                type="button"
                onClick={() => {
                  onSelect(item.session_id);
                  onClose();
                }}
                className={`w-full rounded-xl border p-3 text-left transition ${
                  item.session_id === activeSessionId
                    ? 'border-amber-500/50 bg-amber-500/10'
                    : 'border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:bg-slate-900'
                }`}
              >
                <p className="line-clamp-2 text-xs font-medium text-slate-200">{item.idea}</p>
                <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
                  <span
                    className={
                      item.status === 'complete' ? 'text-emerald-400' : 'text-amber-400'
                    }
                  >
                    {item.status === 'complete' ? 'Complete' : `In progress · R${item.round}`}
                  </span>
                  <span className="font-mono">{item.provider}</span>
                </div>
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
