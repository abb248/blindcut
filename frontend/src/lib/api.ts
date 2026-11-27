export type PlayMode = "quick" | "standard" | "deep";
export type PromptType = "visual_quad" | "minigame" | "reflex_pair" | "fill_blank";

export interface HealthResponse {
  status: string;
  service: string;
  env: string;
  database: {
    connected: boolean;
    database: string;
    pgvector: string | null;
    categories_count: number;
    titles_count: number;
    prompts_count?: number;
  };
}

export interface Category {
  id: string;
  label_tr: string;
  label_en: string;
  description: string;
  axis_index: number;
  weight: number;
}

export interface VisualOption {
  id: string;
  label: string;
  texture: string;
  colors: string[];
  axis_delta: Record<string, number>;
}

export interface ReflexOption {
  id: string;
  label: string;
  axis_delta: Record<string, number>;
}

export interface PromptItem {
  id: string;
  slug: string;
  category_id: string;
  prompt_type: PromptType;
  weight: number;
  payload: Record<string, unknown>;
}

export interface SignalItem {
  prompt_id: string;
  slug: string;
  category_id: string;
  prompt_type: PromptType;
  latency_ms: number;
  change_count: number;
  axis_delta: Record<string, number>;
  raw_choice: Record<string, unknown>;
  free_text?: string | null;
}

export interface SessionSubmitResponse {
  session_id: string;
  mode: PlayMode;
  signal_count: number;
  avg_latency_ms: number;
  total_changes: number;
  provisional_axes: Record<string, number>;
}

export function getApiBaseUrl(): string {
  return (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");
}

export async function fetchHealth(fetchImpl: typeof fetch = fetch): Promise<HealthResponse> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/health`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Health check failed with status ${res.status}`);
  }
  return (await res.json()) as HealthResponse;
}

export async function fetchCategories(fetchImpl: typeof fetch = fetch): Promise<Category[]> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/categories`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Categories request failed with status ${res.status}`);
  }
  const data = (await res.json()) as { categories: Category[] };
  return data.categories;
}

export async function composeSession(
  mode: PlayMode,
  seenSlugs: string[],
  fetchImpl: typeof fetch = fetch
): Promise<{ mode: PlayMode; count: number; prompts: PromptItem[] }> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/sessions/compose`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, seen_slugs: seenSlugs }),
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(`Session compose failed with status ${res.status}`);
  }
  return (await res.json()) as { mode: PlayMode; count: number; prompts: PromptItem[] };
}

export async function submitSession(
  payload: {
    anon_user_id: string;
    mode: PlayMode;
    local_hour: number;
    filters: Record<string, unknown>;
    signals: SignalItem[];
  },
  fetchImpl: typeof fetch = fetch
): Promise<SessionSubmitResponse> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/sessions/submit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(`Session submit failed with status ${res.status}`);
  }
  return (await res.json()) as SessionSubmitResponse;
}
