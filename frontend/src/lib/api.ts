export type PlayMode = "quick" | "standard" | "deep";
export type PromptType = "visual_quad" | "minigame" | "reflex_pair" | "fill_blank";
export type WindowType = "core_match" | "blindspot" | "hidden_gem" | "counter_mood" | "group_pick";
export type FeedbackVerdict = "hit" | "miss" | "already_watched_liked" | "already_watched_disliked";
export type VoteChoice = "up" | "down" | "super_veto";
export type RoomStatus = "lobby" | "playing" | "voting" | "finished";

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
  tagline?: string;
  texture: string;
  illustration?: string;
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

export interface AxisPosteriorView {
  mean: number;
  variance: number;
  precision: number;
  entropy: number;
  confidence: number;
  conflict_variance: number;
  conflict_detected: boolean;
  observation_count: number;
}

export interface ArchetypeView {
  name: string;
  tagline: string;
  mean_confidence: number;
  total_entropy: number;
  conflicted_axes: string[];
}

export interface XaiAttribution {
  slug: string;
  prompt_type: string;
  axis_id: string;
  phi: number;
  signal: string;
}

export interface RecommendationItem {
  window_type: WindowType;
  match_percent: number;
  window_score: number;
  metrics: {
    mahalanobis_distance: number;
    psych_similarity: number;
    semantic_similarity: number;
    ips_weight: number;
  };
  title: {
    id: number;
    tmdb_id: number;
    media_type: "movie" | "tv";
    title: string;
    original_language?: string | null;
    release_year: number | null;
    runtime_minutes: number | null;
    overview: string | null;
    genres: string[];
    poster_path: string | null;
    poster_palette: {
      dominant_hex?: string[];
      lighting_cue?: string;
    };
    trailer_youtube_key?: string | null;
    watch_providers_tr: { id: number; name: string; logo_path: string | null }[];
    popularity: number;
    vote_average: number;
    vibe_axes: Record<string, number>;
  };
  xai: {
    narrative: string;
    top_attributions: XaiAttribution[];
    dominant_axis: string;
  };
}

export interface SessionSubmitResponse {
  session_id: string;
  mode: PlayMode;
  signal_count: number;
  avg_latency_ms: number;
  total_changes: number;
  archetype: ArchetypeView;
  posterior_axes: Record<string, AxisPosteriorView>;
  recommendations: RecommendationItem[];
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

export async function sendFeedback(
  payload: {
    session_id: string;
    title_id: number;
    window_type: WindowType;
    verdict: FeedbackVerdict;
  },
  fetchImpl: typeof fetch = fetch
): Promise<{ id: number; saved: boolean }> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`Feedback failed with status ${res.status}`);
  }
  return (await res.json()) as { id: number; saved: boolean };
}

export async function refineSession(
  sessionId: string,
  excludeTitleIds: number[],
  fetchImpl: typeof fetch = fetch
): Promise<{
  session_id: string;
  archetype: ArchetypeView;
  posterior_axes: Record<string, AxisPosteriorView>;
  recommendations: RecommendationItem[];
}> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/sessions/${sessionId}/refine`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ exclude_title_ids: excludeTitleIds }),
  });
  if (!res.ok) {
    throw new Error(`Refine failed with status ${res.status}`);
  }
  return (await res.json()) as {
    session_id: string;
    archetype: ArchetypeView;
    posterior_axes: Record<string, AxisPosteriorView>;
    recommendations: RecommendationItem[];
  };
}

// ===================== PHASE 2: FRIEND ROOMS =====================

export interface RoomMemberView {
  anon_user_id: string;
  display_name: string;
  submitted: boolean;
  voted: boolean;
}

export interface RoomCandidate {
  title_id: number;
  tmdb_id: number;
  media_type: "movie" | "tv";
  title: string;
  release_year: number | null;
  runtime_minutes: number | null;
  genres: string[];
  poster_path: string | null;
  poster_palette: { dominant_hex?: string[] };
  watch_providers_tr: { id: number; name: string; logo_path: string | null }[];
  vote_average: number;
  group_match_percent: number;
  least_misery_percent: number;
  nash_welfare_percent: number;
  is_pareto_optimal: boolean;
  member_scores: Record<string, number>;
}

export interface CompatibilityPair {
  member_a: string;
  member_b: string;
  compatibility_percent: number;
}

export interface VibeMap2DData {
  members: { anon_user_id: string; display_name: string; x: number; y: number }[];
  candidates: { title_id: number; title: string; x: number; y: number; group_match_percent: number }[];
}

export interface RoomState {
  code: string;
  host_anon_id: string;
  mode: PlayMode;
  status: RoomStatus;
  winning_title_id: number | null;
  members: RoomMemberView[];
  prompts: PromptItem[];
  candidates: RoomCandidate[];
  compatibility: {
    pairs: CompatibilityPair[];
    most_aligned: CompatibilityPair | null;
    most_opposite: CompatibilityPair | null;
  } | null;
  vibe_map_2d: VibeMap2DData | null;
  vote_tally: Record<
    string,
    { up: number; down: number; vetoed: boolean; net: number; group_match_percent: number }
  >;
}

export async function createRoom(
  payload: { host_anon_id: string; display_name: string; mode: PlayMode },
  fetchImpl: typeof fetch = fetch
): Promise<RoomState> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/rooms`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Create room failed (${res.status})`);
  return (await res.json()) as RoomState;
}

export async function joinRoom(
  code: string,
  payload: { anon_user_id: string; display_name: string },
  fetchImpl: typeof fetch = fetch
): Promise<RoomState> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/rooms/${encodeURIComponent(code)}/join`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Join room failed (${res.status})`);
  return (await res.json()) as RoomState;
}

export async function getRoom(code: string, fetchImpl: typeof fetch = fetch): Promise<RoomState> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/rooms/${encodeURIComponent(code)}`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`Room not found (${res.status})`);
  return (await res.json()) as RoomState;
}

export async function startRoom(
  code: string,
  hostAnonId: string,
  fetchImpl: typeof fetch = fetch
): Promise<RoomState> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/rooms/${encodeURIComponent(code)}/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ host_anon_id: hostAnonId }),
  });
  if (!res.ok) throw new Error(`Start room failed (${res.status})`);
  return (await res.json()) as RoomState;
}

export async function submitRoomSignals(
  code: string,
  payload: { anon_user_id: string; local_hour: number; signals: SignalItem[] },
  fetchImpl: typeof fetch = fetch
): Promise<RoomState> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/rooms/${encodeURIComponent(code)}/submit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Submit room signals failed (${res.status})`);
  return (await res.json()) as RoomState;
}

export async function voteRoom(
  code: string,
  payload: { anon_user_id: string; votes: Record<string, VoteChoice> },
  fetchImpl: typeof fetch = fetch
): Promise<RoomState> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/rooms/${encodeURIComponent(code)}/vote`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Vote failed (${res.status})`);
  return (await res.json()) as RoomState;
}

export interface CollectivePulse {
  session_count: number;
  dominant_axis: string;
  dominant_pole: "positive" | "negative";
  dominant_share_percent: number;
  avg_latency_ms: number;
  mood_phrase: string;
}

export async function fetchCollectivePulse(
  fetchImpl: typeof fetch = fetch
): Promise<CollectivePulse> {
  const res = await fetchImpl(`${getApiBaseUrl()}/api/pulse/today`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Pulse failed (${res.status})`);
  return (await res.json()) as CollectivePulse;
}
