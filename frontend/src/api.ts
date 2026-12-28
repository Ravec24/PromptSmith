import type {
  AnswerItem,
  ConfigureProviderPayload,
  HealthResponse,
  PromptStyle,
  ProviderChoice,
  SessionResponse,
  SessionSummary,
} from './types';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (body?.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // Fallback to status message.
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/api/health');
}

export function updateProviderConfig(
  payload: ConfigureProviderPayload,
): Promise<HealthResponse> {
  return request<HealthResponse>('/api/config', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function fetchSessions(): Promise<SessionSummary[]> {
  return request<SessionSummary[]>('/api/sessions');
}

export function fetchSession(sessionId: string): Promise<SessionResponse> {
  return request<SessionResponse>(`/api/sessions/${encodeURIComponent(sessionId)}`);
}

export function deleteSession(sessionId: string): Promise<{ deleted: boolean }> {
  return request<{ deleted: boolean }>(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'DELETE',
  });
}

export function createSession(payload: {
  idea: string;
  target_model: string;
  provider: ProviderChoice;
  style: PromptStyle;
}): Promise<SessionResponse> {
  return request<SessionResponse>('/api/sessions', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function submitAnswers(
  sessionId: string,
  payload: { answers: AnswerItem[]; generate_now: boolean },
): Promise<SessionResponse> {
  return request<SessionResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/answer`, {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function refinePrompt(sessionId: string, instruction: string): Promise<SessionResponse> {
  return request<SessionResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/refine`, {
    method: 'POST',
    body: JSON.stringify({ instruction }),
  });
}

export function savePromptEdit(
  sessionId: string,
  finalPrompt: string,
): Promise<SessionResponse> {
  return request<SessionResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/prompt`, {
    method: 'PUT',
    body: JSON.stringify({ final_prompt: finalPrompt }),
  });
}
