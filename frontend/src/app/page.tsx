import Link from "next/link";
import {
  fetchCategories,
  fetchCollectivePulse,
  fetchHealth,
  type Category,
  type CollectivePulse,
  type HealthResponse,
} from "@/lib/api";

export const dynamic = "force-dynamic";

const MODES = [
  {
    id: "quick",
    name: "Quick Cut",
    meta: "10 prompts · ~2 min",
    desc: "3 mood scenes, 5 quick instinct pairs, 1 pulse rhythm, and 1 open-ended prompt.",
    recommended: false,
  },
  {
    id: "standard",
    name: "Standard Cut",
    meta: "16 prompts · ~3–4 min",
    desc: "All 8 mood axes: 5 scenes, 8 instinct pairs, 1 pulse rhythm, and 2 scenario prompts.",
    recommended: true,
  },
  {
    id: "deep",
    name: "Deep Cut",
    meta: "22 prompts · ~5 min",
    desc: "High-precision profile: 7 scenes, 11 instinct pairs, 1 pulse rhythm, and 3 scenarios.",
    recommended: false,
  },
] as const;

export default async function HomePage() {
  let health: HealthResponse | null = null;
  let categories: Category[] = [];
  let pulse: CollectivePulse | null = null;
  let apiError: string | null = null;

  try {
    [health, categories, pulse] = await Promise.all([
      fetchHealth(),
      fetchCategories(),
      fetchCollectivePulse().catch(() => null),
    ]);
  } catch (err) {
    apiError = err instanceof Error ? err.message : "Could not connect to backend";
  }

  return (
    <main className="mx-auto flex min-h-screen max-w-4xl flex-col justify-between px-6 py-12">
      <header className="flex items-center justify-between border-b border-white/10 pb-6">
        <div className="flex items-center gap-3">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-amber-400" />
          <span className="text-lg font-semibold tracking-[0.2em] uppercase">Blindcut</span>
        </div>
        <span
          className={`rounded-full px-3 py-1 text-xs font-medium ${
            health
              ? "border border-emerald-400/30 bg-emerald-400/10 text-emerald-300"
              : "border border-rose-400/30 bg-rose-400/10 text-rose-300"
          }`}
        >
          {health
            ? `${health.database.titles_count} titles · ${health.database.prompts_count ?? 0} prompts · Live`
            : "Backend offline"}
        </span>
      </header>

      <section className="my-10 space-y-8">
        <div className="space-y-4">
          <p className="text-xs tracking-[0.25em] text-amber-300/80 uppercase">
            Subconscious Film &amp; Series Discovery Game
          </p>
          <h1 className="font-display text-4xl font-semibold tracking-tight text-stone-50 sm:text-5xl">
            We don&apos;t ask what to watch.
            <span className="block text-stone-300">We read the mood you&apos;re in.</span>
          </h1>
          <p className="max-w-2xl text-base leading-relaxed text-stone-300">
            Break the recommendation bubble with atmospheric scenes, crisp gut-instinct pairs, a
            live BPM pulse dial, and open-ended story prompts. Pick how deep you want to go:
          </p>
          {pulse && pulse.session_count > 0 && (
            <div className="inline-flex flex-wrap items-center gap-2 rounded-full border border-amber-400/25 bg-amber-400/[0.06] px-4 py-1.5 text-xs text-amber-200/90">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-400" />
              <span>
                Collective Pulse ({pulse.session_count} scans):{" "}
                <strong>{pulse.dominant_share_percent}%</strong> of players are craving{" "}
                <strong>{pulse.mood_phrase}</strong> right now.
              </span>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          {MODES.map((m) => (
            <Link
              key={m.id}
              href={`/play?mode=${m.id}`}
              className={`group flex flex-col justify-between rounded-2xl border p-5 transition duration-200 hover:-translate-y-0.5 ${
                m.recommended
                  ? "border-amber-400/50 bg-amber-400/[0.07] hover:border-amber-300"
                  : "border-white/10 bg-white/[0.03] hover:border-white/30"
              }`}
            >
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-base font-semibold text-stone-100">{m.name}</span>
                  {m.recommended && (
                    <span className="rounded-full bg-amber-400/20 px-2 py-0.5 text-[10px] font-semibold text-amber-200 uppercase">
                      Default
                    </span>
                  )}
                </div>
                <p className="font-mono text-xs text-amber-300/80">{m.meta}</p>
                <p className="text-[13px] leading-relaxed text-stone-300">{m.desc}</p>
              </div>
              <span className="mt-5 inline-flex items-center text-xs font-semibold text-stone-200 group-hover:text-amber-300">
                Start →
              </span>
            </Link>
          ))}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-sky-400/30 bg-sky-400/[0.06] p-5">
          <div className="space-y-1">
            <span className="text-[10px] font-semibold tracking-[0.25em] text-sky-300 uppercase">
              Multiplayer · Group Consensus
            </span>
            <h2 className="text-lg font-semibold text-stone-100">Watching with friends?</h2>
            <p className="text-xs text-stone-300">
              Open a 4-letter lobby, scan secretly on your phones, and lock in a bridge film
              everyone loves — complete with a shared Vibe Map and Secret Veto.
            </p>
          </div>
          <Link
            href="/room"
            className="shrink-0 rounded-xl bg-sky-400 px-5 py-2.5 text-sm font-semibold text-stone-950 transition hover:bg-sky-300"
          >
            Open / Join Friend Room →
          </Link>
        </div>

        {apiError ? (
          <div className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-4 text-sm text-rose-200">
            Backend API unreachable ({apiError}). Start FastAPI on{" "}
            <code className="rounded bg-black/40 px-1.5 py-0.5">localhost:8000</code> and refresh.
          </div>
        ) : (
          <details className="rounded-2xl border border-white/10 bg-white/[0.02] p-4">
            <summary className="cursor-pointer text-xs font-semibold tracking-[0.2em] text-stone-300 uppercase">
              {categories.length} Cinematic &amp; Psychological Axes Analyzed
            </summary>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {categories.map((cat) => (
                <div
                  key={cat.id}
                  className="rounded-xl border border-white/10 bg-white/[0.03] p-3.5"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-medium text-stone-100">{cat.label_en}</span>
                    <span className="font-mono text-xs text-stone-400">#{cat.axis_index}</span>
                  </div>
                  <p className="mt-1 text-xs text-stone-400">{cat.description}</p>
                </div>
              ))}
            </div>
          </details>
        )}
      </section>

      <footer className="flex items-center justify-between border-t border-white/10 pt-6 text-xs text-stone-400">
        <span>Blindcut · Mood-First Cinema Discovery</span>
        <span>Solo &amp; Group Mode</span>
      </footer>
    </main>
  );
}
