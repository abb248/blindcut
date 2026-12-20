import { describe, expect, it } from "vitest";
import { fetchCategories, fetchHealth, getApiBaseUrl } from "../src/lib/api";

describe("Blindcut API client", () => {
  it("normalizes trailing slashes on base URL", () => {
    process.env.NEXT_PUBLIC_API_URL = "http://localhost:8000/";
    expect(getApiBaseUrl()).toBe("http://localhost:8000");
  });

  it("parses health response payload", async () => {
    const fakeFetch = (async () =>
      new Response(
        JSON.stringify({
          status: "ok",
          service: "blindcut-api",
          env: "development",
          database: {
            connected: true,
            database: "postgres",
            pgvector: "0.8.2",
            categories_count: 8,
            titles_count: 0,
          },
        }),
        { status: 200 }
      )) as unknown as typeof fetch;

    const health = await fetchHealth(fakeFetch);
    expect(health.status).toBe("ok");
    expect(health.database.pgvector).toBe("0.8.2");
  });

  it("throws on non-OK category response", async () => {
    const failingFetch = (async () =>
      new Response("error", { status: 503 })) as unknown as typeof fetch;

    await expect(fetchCategories(failingFetch)).rejects.toThrow("503");
  });
});
