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
