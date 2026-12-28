'use client';

import { useEffect, useState } from 'react';
import { AlertCircle, Hammer, History, Plus, SlidersHorizontal } from 'lucide-react';
import {
  createSession,
  deleteSession,
  fetchHealth,
  fetchSession,
  fetchSessions,
  refinePrompt,
  savePromptEdit,
  submitAnswers,
  updateProviderConfig,
} from '@/api';
import { HistoryDrawer } from '@/components/HistoryDrawer';
import { IdeaComposer } from '@/components/IdeaComposer';
import { PromptStudio } from '@/components/PromptStudio';
import { QuestionWorkshop } from '@/components/QuestionWorkshop';
import { SettingsModal } from '@/components/SettingsModal';
import type {
  AnswerItem,
  ConfigureProviderPayload,
  HealthResponse,
  PromptStyle,
  ProviderChoice,
  SessionResponse,
  SessionSummary,
} from '@/types';

export default function HomePage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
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
    style: PromptStyle;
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

  const handleSaveEdit = async (text: string) => {
    if (!session) return;
    setError(null);
    setLoading(true);
    try {
      const updated = await savePromptEdit(session.session_id, text);
      setSession(updated);
      refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save edit.');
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

  const handleDeleteSession = async (sessionId: string) => {
    try {
      await deleteSession(sessionId);
      if (session?.session_id === sessionId) setSession(null);
      refreshSessions();
    } catch {
      setError('Could not delete session.');
    }
  };

  const handleSaveSettings = async (payload: ConfigureProviderPayload) => {
    const updated = await updateProviderConfig(payload);
    setHealth(updated);
  };

  const currentStep = !session ? 1 : session.status === 'needs_info' ? 2 : 3;
  const activeEngine = session
    ? `${session.provider} · ${session.model}`
    : health
      ? `${health.active_provider} · ${health.model}`
      : 'connecting';

  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-30 border-b border-zinc-900 bg-zinc-950/80 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
          <button
            type="button"
            onClick={() => {
              setSession(null);
              setError(null);
            }}
            className="flex items-center gap-2.5 text-left"
          >
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-amber-300 to-orange-500 text-zinc-950 shadow-[0_0_20px_-4px_rgba(245,158,11,0.6)]">
              <Hammer className="h-4 w-4" />
            </div>
            <span className="text-sm font-semibold tracking-tight text-white">
              PromptSmith
            </span>
          </button>

          {/* Pipeline Step Indicator */}
          <nav className="hidden items-center gap-1 rounded-full border border-zinc-800/80 bg-zinc-900/70 px-1.5 py-1 text-[11px] font-medium md:flex">
            {[
              { step: 1, label: '01 Idea' },
              { step: 2, label: '02 Clarify' },
              { step: 3, label: '03 Studio' },
            ].map(({ step, label }) => {
              const active = currentStep === step;
              const done = currentStep > step;
              return (
                <span
                  key={step}
                  className={`rounded-full px-2.5 py-0.5 transition ${
                    active
                      ? 'bg-amber-400/15 text-amber-300'
                      : done
                        ? 'text-emerald-400'
                        : 'text-zinc-500'
                  }`}
                >
                  {label}
                </span>
              );
            })}
          </nav>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900/80 px-2.5 py-1.5 font-mono text-[11px] text-zinc-300 transition hover:border-zinc-700 hover:text-white"
              title="Configure LLM Engine"
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health?.active_provider === 'gemini'
                    ? 'bg-emerald-400'
                    : 'bg-amber-400'
                }`}
              />
              <span className="hidden lg:inline">{activeEngine}</span>
              <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-400" />
            </button>

            <button
              type="button"
              onClick={() => {
                refreshSessions();
                setDrawerOpen(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900/80 px-2.5 py-1.5 text-xs font-medium text-zinc-300 transition hover:border-zinc-700 hover:text-white"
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
                className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 px-2.5 py-1.5 text-xs font-medium text-white transition hover:bg-zinc-700"
              >
                <Plus className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">New</span>
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-7 sm:px-6 sm:py-9">
        {error && (
          <div className="mx-auto mb-5 flex max-w-4xl items-center gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{error}</span>
          </div>
        )}

        {!session && (
          <IdeaComposer
            health={health}
            loading={loading}
            onOpenSettings={() => setSettingsOpen(true)}
            onSubmit={handleCreate}
          />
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
            onSaveEdit={handleSaveEdit}
            onReset={() => {
              setSession(null);
              setError(null);
            }}
          />
        )}
      </main>

      <HistoryDrawer
        open={drawerOpen}
        sessions={sessions}
        activeSessionId={session?.session_id}
        onClose={() => setDrawerOpen(false)}
        onSelect={handleSelectSession}
        onDelete={handleDeleteSession}
      />

      <SettingsModal
        open={settingsOpen}
        health={health}
        onClose={() => setSettingsOpen(false)}
        onSave={handleSaveSettings}
      />
    </div>
  );
}
