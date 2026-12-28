'use client';

import { useEffect, useState } from 'react';
import { CheckCircle2, KeyRound, Loader2, Server, X } from 'lucide-react';
import type { ConfigureProviderPayload, HealthResponse, ProviderChoice } from '@/types';

interface SettingsModalProps {
  open: boolean;
  health: HealthResponse | null;
  onClose: () => void;
  onSave: (payload: ConfigureProviderPayload) => Promise<void>;
}

export function SettingsModal({ open, health, onClose, onSave }: SettingsModalProps) {
  const [geminiKey, setGeminiKey] = useState('');
  const [geminiModel, setGeminiModel] = useState(health?.gemini_model ?? 'gemini-2.5-flash');
  const [ollamaHost, setOllamaHost] = useState(health?.ollama_host ?? 'http://localhost:11434');
  const [ollamaModel, setOllamaModel] = useState(health?.ollama_model ?? 'llama3.2');
  const [defaultProvider, setDefaultProvider] = useState<ProviderChoice>('auto');
  const [persistEnv, setPersistEnv] = useState(true);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (health) {
      setGeminiModel(health.gemini_model);
      setOllamaHost(health.ollama_host);
      setOllamaModel(health.ollama_model);
    }
  }, [health, open]);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await onSave({
        ...(geminiKey.trim() ? { google_api_key: geminiKey.trim() } : {}),
        gemini_model: geminiModel.trim(),
        ollama_host: ollamaHost.trim(),
        ollama_model: ollamaModel.trim(),
        default_provider: defaultProvider,
        persist_env: persistEnv,
      });
      setGeminiKey('');
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs">
      <div className="w-full max-w-md rounded-2xl border border-zinc-800 bg-zinc-950 p-5 shadow-2xl">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h3 className="text-base font-semibold text-white">Engine Settings</h3>
            <p className="text-xs text-zinc-500">
              Connect a live LLM or stay on the smart local engine.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-white"
            aria-label="Close settings"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
            <div className="mb-2 flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-200">
                <KeyRound className="h-3.5 w-3.5 text-amber-400" />
                Google Gemini
              </span>
              {health?.has_gemini_key && (
                <span className="inline-flex items-center gap-1 text-[10.5px] text-emerald-400">
                  <CheckCircle2 className="h-3 w-3" />
                  Key set
                </span>
              )}
            </div>
            <input
              type="password"
              value={geminiKey}
              onChange={(e) => setGeminiKey(e.target.value)}
              placeholder={
                health?.has_gemini_key
                  ? 'Leave blank to keep existing key'
                  : 'Paste GOOGLE_API_KEY...'
              }
              className="mb-2 w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-500 outline-none focus:border-amber-500/50"
            />
            <input
              type="text"
              value={geminiModel}
              onChange={(e) => setGeminiModel(e.target.value)}
              placeholder="gemini-2.5-flash"
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-300 outline-none focus:border-amber-500/50"
            />
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
            <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-zinc-200">
              <Server className="h-3.5 w-3.5 text-indigo-400" />
              Ollama (Local)
            </div>
            <div className="grid grid-cols-2 gap-2">
              <input
                type="text"
                value={ollamaHost}
                onChange={(e) => setOllamaHost(e.target.value)}
                placeholder="http://localhost:11434"
                className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-[11px] text-zinc-300 outline-none focus:border-amber-500/50"
              />
              <input
                type="text"
                value={ollamaModel}
                onChange={(e) => setOllamaModel(e.target.value)}
                placeholder="llama3.2"
                className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-[11px] text-zinc-300 outline-none focus:border-amber-500/50"
              />
            </div>
          </div>

          <div className="flex items-center justify-between gap-3">
            <label className="text-xs text-zinc-400">Default Engine</label>
            <select
              value={defaultProvider}
              onChange={(e) => setDefaultProvider(e.target.value as ProviderChoice)}
              className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 outline-none"
            >
              <option value="auto">Auto-detect</option>
              <option value="gemini">Google Gemini</option>
              <option value="ollama">Ollama</option>
              <option value="demo">Smart Local Engine</option>
            </select>
          </div>

          <label className="flex items-center gap-2 text-xs text-zinc-400">
            <input
              type="checkbox"
              checked={persistEnv}
              onChange={(e) => setPersistEnv(e.target.checked)}
              className="rounded border-zinc-700 accent-amber-400"
            />
            Save locally to gitignored <code className="text-zinc-300">.env</code>
          </label>

          <div className="flex justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-zinc-800 px-3.5 py-2 text-xs text-zinc-300 hover:text-white"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-400 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-300 disabled:opacity-50"
            >
              {saving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              Save Settings
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
