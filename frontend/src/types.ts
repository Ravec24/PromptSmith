export type ProviderChoice = 'auto' | 'gemini' | 'ollama' | 'demo';
export type SessionStatus = 'needs_info' | 'complete';

export interface QuestionItem {
  id: string;
  dimension: string;
  question: string;
  placeholder: string;
  options: string[];
}

export interface AnswerItem {
  question_id: string;
  question: string;
  answer: string;
}

export interface HistoryEntry {
  role: 'user' | 'assistant' | 'system';
  content: string;
  round: number;
}

export interface SessionResponse {
  session_id: string;
  status: SessionStatus;
  idea: string;
  target_model: string;
  round: number;
  max_rounds: number;
  provider: string;
  model: string;
  coverage: Record<string, boolean>;
  coverage_percent: number;
  questions: QuestionItem[];
  requirements: Record<string, string>;
  final_prompt: string | null;
  sections: Record<string, string>;
  rationale: string | null;
  version: number;
  history: HistoryEntry[];
  created_at: string;
  updated_at: string;
}

export interface SessionSummary {
  session_id: string;
  idea: string;
  status: SessionStatus;
  round: number;
  provider: string;
  updated_at: string;
}

export interface HealthResponse {
  status: string;
  active_provider: string;
  model: string;
  available_providers: string[];
  max_rounds: number;
}

export const DIMENSION_META: { key: string; label: string }[] = [
  { key: 'goal', label: 'Goal' },
  { key: 'audience', label: 'Audience / Role' },
  { key: 'context', label: 'Context & Inputs' },
  { key: 'output_format', label: 'Output Format' },
  { key: 'constraints', label: 'Constraints' },
  { key: 'tone', label: 'Tone & Style' },
];
