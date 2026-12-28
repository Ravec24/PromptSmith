'use client';

import { useState } from 'react';
import { Clock, Search, Trash2, X } from 'lucide-react';
import type { SessionSummary } from '@/types';

interface HistoryDrawerProps {
  open: boolean;
  sessions: SessionSummary[];
  activeSessionId?: string;
  onClose: () => void;
  onSelect: (sessionId: string) => void;
  onDelete: (sessionId: string) => void;
}

export function HistoryDrawer({
  open,
  sessions,
  activeSessionId,
  onClose,
  onSelect,
  onDelete,
}: HistoryDrawerProps) {
  const [query, setQuery] = useState('');

  if (!open) return null;

  const filtered = sessions.filter((s) =>
    s.idea.toLowerCase().includes(query.trim().toLowerCase()),
  );

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/70 backdrop-blur-xs">
      <div className="flex h-full w-full max-w-sm flex-col border-l border-zinc-800 bg-zinc-950 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Clock className="h-4 w-4 text-amber-400" />
            Saved Sessions ({sessions.length})
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-zinc-400 transition hover:bg-zinc-800 hover:text-white"
            aria-label="Close history"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="border-b border-zinc-900 p-3">
          <div className="relative">
            <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-zinc-500" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search past ideas..."
              className="w-full rounded-lg border border-zinc-800 bg-zinc-900 py-2 pl-8 pr-3 text-xs text-zinc-200 placeholder-zinc-500 outline-none focus:border-amber-500/50"
            />
          </div>
        </div>

        <div className="flex-1 space-y-2 overflow-y-auto p-3">
          {filtered.length === 0 ? (
            <p className="py-12 text-center text-xs text-zinc-500">
              {sessions.length === 0
                ? 'No saved sessions yet. Start with an idea to see it here.'
                : 'No sessions match your search.'}
            </p>
          ) : (
            filtered.map((item) => (
              <div
                key={item.session_id}
                className={`group flex items-start gap-2 rounded-xl border p-3 transition ${
                  item.session_id === activeSessionId
                    ? 'border-amber-500/50 bg-amber-500/10'
                    : 'border-zinc-800 bg-zinc-900/60 hover:border-zinc-700 hover:bg-zinc-900'
                }`}
              >
                <button
                  type="button"
                  onClick={() => {
                    onSelect(item.session_id);
                    onClose();
                  }}
                  className="min-w-0 flex-1 text-left"
                >
                  <p className="line-clamp-2 text-xs font-medium text-zinc-200">{item.idea}</p>
                  <div className="mt-2 flex items-center gap-2 text-[10.5px] text-zinc-500">
                    <span
                      className={
                        item.status === 'complete' ? 'text-emerald-400' : 'text-amber-400'
                      }
                    >
                      {item.status === 'complete'
                        ? `Ready · ${item.quality_score}/100`
                        : `Round ${item.round}`}
                    </span>
                    <span>·</span>
                    <span className="uppercase">{item.style}</span>
                  </div>
                </button>
                <button
                  type="button"
                  onClick={() => onDelete(item.session_id)}
                  className="rounded-lg p-1.5 text-zinc-600 opacity-0 transition hover:bg-zinc-800 hover:text-rose-400 group-hover:opacity-100"
                  aria-label="Delete session"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
