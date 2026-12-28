'use client';

import { useEffect, useState } from 'react';
import { AlertCircle, Hammer, History, Plus } from 'lucide-react';
import {
  createSession,
  fetchHealth,
  fetchSession,
  fetchSessions,
  refinePrompt,
  submitAnswers,
} from '@/api';
import { HistoryDrawer } from '@/components/HistoryDrawer';
import { IdeaComposer } from '@/components/IdeaComposer';
import { PromptStudio } from '@/components/PromptStudio';
import { QuestionWorkshop } from '@/components/QuestionWorkshop';
import type {
  AnswerItem,
  HealthResponse,
  ProviderChoice,
  SessionResponse,
  SessionSummary,
} from '@/types';

export default function HomePage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshSessions = async () => {
    try {
      const list = await fetchSessions();
      setSessions(list);
    } catch {
      // Non-blocking.
    }
  };

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setError('Could not connect to the PromptSmith backend on localhost:8000.'));
    refreshSessions();
  }, []);

  const handleCreate = async (payload: {
    idea: string;
    target_model: string;
    provider: ProviderChoice;
  }) => {
    setError(null);
    setLoading(true);
    try {
      const created = await createSession(payload);
      setSession(created);
      refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start session.');
    } finally {
      setLoading(false);
    }
  };

  const handleAnswer = async (answers: AnswerItem[], generateNow: boolean) => {
    if (!session) return;
    setError(null);
    setLoading(true);
    try {
      const updated = await submitAnswers(session.session_id, {
        answers,
        generate_now: generateNow,
      });
      setSession(updated);
      refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to process answers.');
    } finally {
      setLoading(false);
    }
  };

  const handleRefine = async (instruction: string) => {
    if (!session) return;
    setError(null);
    setLoading(true);
    try {
      const updated = await refinePrompt(session.session_id, instruction);
      setSession(updated);
      refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to refine prompt.');
    } finally {
      setLoading(false);
    }
  };

  const handleSelectSession = async (sessionId: string) => {
    setError(null);
    setLoading(true);
    try {
      const loaded = await fetchSession(sessionId);
      setSession(loaded);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load session.');
    } finally {
      setLoading(false);
    }
  };

  const activeProviderLabel = session
    ? `${session.provider} · ${session.model}`
    : health
      ? `${health.active_provider} · ${health.model}`
      : 'connecting...';

  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/75 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <button
            type="button"
            onClick={() => {
              setSession(null);
              setError(null);
            }}
            className="flex items-center gap-2.5 text-left"
          >
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-amber-400 to-orange-500 text-slate-950 shadow-md shadow-amber-500/20">
              <Hammer className="h-4 w-4" />
            </div>
            <div>
              <span className="block text-sm font-semibold tracking-tight text-white">
                PromptSmith
              </span>
              <span className="hidden text-[11px] text-slate-400 sm:block">
                Local Prompt Studio · Next.js
              </span>
            </div>
          </button>

          <div className="flex items-center gap-2">
            <span className="hidden items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900/80 px-3 py-1 font-mono text-[11px] text-slate-300 md:inline-flex">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health ? 'bg-emerald-400' : 'bg-amber-400 animate-pulse'
                }`}
              />
              {activeProviderLabel}
            </span>

            <button
              type="button"
              onClick={() => {
                refreshSessions();
                setDrawerOpen(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-slate-700 hover:text-white"
            >
              <History className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">History</span>
            </button>

            {session && (
              <button
                type="button"
                onClick={() => {
                  setSession(null);
                  setError(null);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-slate-700"
              >
                <Plus className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">New</span>
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6 sm:py-12">
        {error && (
          <div className="mx-auto mb-6 flex max-w-3xl items-center gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{error}</span>
          </div>
        )}

        {!session && (
          <IdeaComposer health={health} loading={loading} onSubmit={handleCreate} />
        )}

        {session && session.status === 'needs_info' && (
          <QuestionWorkshop
            session={session}
            loading={loading}
            onSubmitAnswers={handleAnswer}
          />
        )}

        {session && session.status === 'complete' && (
          <PromptStudio
            session={session}
            loading={loading}
            onRefine={handleRefine}
            onReset={() => {
              setSession(null);
              setError(null);
            }}
          />
        )}
      </main>

      <footer className="border-t border-slate-900 py-4 text-center text-xs text-slate-500">
        PromptSmith runs locally · Configure{' '}
        <code className="text-slate-400">GOOGLE_API_KEY</code> or{' '}
        <code className="text-slate-400">OLLAMA_MODEL</code> in{' '}
        <code className="text-slate-400">.env</code> for live LLM generation
      </footer>

      <HistoryDrawer
        open={drawerOpen}
        sessions={sessions}
        activeSessionId={session?.session_id}
        onClose={() => setDrawerOpen(false)}
        onSelect={handleSelectSession}
      />
    </div>
  );
}
