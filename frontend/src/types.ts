export type ProviderChoice = 'auto' | 'gemini' | 'ollama' | 'demo';
export type PromptStyle = 'structured' | 'concise' | 'cot' | 'json';
export type SessionStatus = 'needs_info' | 'complete';

export interface QuestionItem {
  id: string;
  dimension: string;
  question: string;
  why: string;
  placeholder: string;
  options: string[];
}

export interface AnswerItem {
  question_id: string;
  question: string;
  answer: string;
}

export interface QualityCheck {
  id: string;
  label: string;
  passed: boolean;
  tip: string;
}

export interface QualityBreakdown {
  score: number;
  grade: string;
  checks: QualityCheck[];
}

export interface PromptVersion {
  version: number;
  final_prompt: string;
  system_prompt: string;
  user_template: string;
  sections: Record<string, string>;
  rationale: string;
  instruction: string;
  quality_score: number;
  created_at: string;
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
  style: PromptStyle;
  round: number;
  max_rounds: number;
  provider: string;
  model: string;
  coverage: Record<string, boolean>;
  coverage_percent: number;
  questions: QuestionItem[];
  requirements: Record<string, string>;
  final_prompt: string | null;
  system_prompt: string;
  user_template: string;
  sections: Record<string, string>;
  rationale: string | null;
  quality: QualityBreakdown | null;
  version: number;
  versions: PromptVersion[];
  history: HistoryEntry[];
  created_at: string;
  updated_at: string;
}

export interface SessionSummary {
  session_id: string;
  idea: string;
  status: SessionStatus;
  style: PromptStyle;
  round: number;
  provider: string;
  quality_score: number;
  updated_at: string;
}

export interface HealthResponse {
  status: string;
  active_provider: string;
  model: string;
  available_providers: string[];
  has_gemini_key: boolean;
  has_ollama_config: boolean;
  gemini_model: string;
  ollama_host: string;
  ollama_model: string;
  max_rounds: number;
}

export interface ConfigureProviderPayload {
  google_api_key?: string;
  gemini_model?: string;
  ollama_host?: string;
  ollama_model?: string;
  default_provider?: ProviderChoice;
  persist_env?: boolean;
}

export const DIMENSION_META: { key: string; label: string }[] = [
  { key: 'goal', label: 'Goal' },
  { key: 'audience', label: 'Audience / Role' },
  { key: 'context', label: 'Context & Inputs' },
  { key: 'output_format', label: 'Output Format' },
  { key: 'constraints', label: 'Constraints' },
  { key: 'tone', label: 'Tone & Style' },
];

export const STYLE_PRESETS: {
  id: PromptStyle;
  label: string;
  hint: string;
}[] = [
  { id: 'structured', label: 'Structured', hint: 'Full sections + guardrails' },
  { id: 'concise', label: 'Concise', hint: 'Tight, high-signal format' },
  { id: 'cot', label: 'Step-by-Step', hint: 'Guided reasoning flow' },
  { id: 'json', label: 'JSON Schema', hint: 'Strict machine-readable' },
];
