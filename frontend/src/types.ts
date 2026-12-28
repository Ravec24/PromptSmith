export type ProviderChoice = 'auto' | 'gemini' | 'ollama' | 'demo';
export type PromptStyle = 'structured' | 'co_star' | 'risen' | 'concise' | 'cot' | 'json';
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

export interface LintFinding {
  id: string;
  severity: 'error' | 'warning' | 'info';
  title: string;
  detail: string;
  fix: string;
}

export interface ModelConfigHint {
  model_family: string;
  framework: string;
  temperature: number;
  reasoning_effort: string;
  response_format: string;
  max_tokens_hint: number;
  estimated_tokens: number;
  optimization_note: string;
  schema_stub: string;
}

export interface EvalTestCase {
  id: string;
  kind: string;
  sample_input: string;
  expected_behavior: string;
}

export interface RubricCriterion {
  criterion: string;
  pass_bar: string;
  weight: string;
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
  framework: string;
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
  lint_findings: LintFinding[];
  model_config_hint: ModelConfigHint | null;
  eval_cases: EvalTestCase[];
  eval_rubric: RubricCriterion[];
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
  { id: 'structured', label: 'Auto Native', hint: 'Model-optimal format' },
  { id: 'co_star', label: 'CO-STAR', hint: 'Writing & strategy' },
  { id: 'risen', label: 'RISEN', hint: 'Complex / technical' },
  { id: 'cot', label: 'Reasoning', hint: 'Thinking protocol' },
  { id: 'concise', label: 'Concise', hint: 'Low-verbosity output' },
  { id: 'json', label: 'JSON Schema', hint: 'API / structured data' },
];
