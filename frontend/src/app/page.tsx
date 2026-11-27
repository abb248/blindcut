import { fetchCategories, fetchHealth, type Category, type HealthResponse } from "@/lib/api";

export const dynamic = "force-dynamic";

export default async function HomePage() {
  let health: HealthResponse | null = null;
  let categories: Category[] = [];
  let apiError: string | null = null;

  try {
    [health, categories] = await Promise.all([fetchHealth(), fetchCategories()]);
  } catch (err) {
    apiError = err instanceof Error ? err.message : "Backend bağlantısı kurulamadı";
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
            ? `API + pgvector ${health.database.pgvector ?? "?"} · ${health.database.titles_count} yapım`
            : "Backend bekleniyor"}
        </span>
      </header>

      <section className="my-12 space-y-6">
        <p className="text-xs tracking-[0.25em] text-amber-300/80 uppercase">
          Bilinçaltı Film &amp; Dizi Keşif Motoru · v0.1 İskelet
        </p>
        <h1 className="text-4xl font-semibold tracking-tight text-stone-100 sm:text-5xl">
          Ne izleyeceğini sormuyoruz.
          <span className="block text-stone-400">Şu anki ruh halini okuyoruz.</span>
        </h1>
        <p className="max-w-2xl text-base leading-relaxed text-stone-400">
          Görsel dokular, kısa mikro-oyunlar, refleks ikilileri ve pasif davranışsal sinyallerle
          filtre balonunu kır — tek başına veya arkadaş odasında 60 saniyede karar ver.
        </p>

        {apiError ? (
          <div className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-4 text-sm text-rose-200">
            Backend API&apos;ye ulaşılamadı ({apiError}). FastAPI sunucusunu{" "}
            <code className="rounded bg-black/40 px-1.5 py-0.5">localhost:8000</code> üzerinde
            başlatıp sayfayı yenile.
          </div>
        ) : (
          <div className="space-y-3 pt-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold tracking-[0.2em] text-stone-400 uppercase">
                Supabase&apos;den Yüklenen 8 Psikolojik &amp; Sinematik Eksen
              </h2>
              <span className="text-xs text-stone-500">{categories.length} aktif kategori</span>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {categories.map((cat) => (
                <div
                  key={cat.id}
                  className="rounded-xl border border-white/10 bg-white/[0.03] p-4 transition hover:border-amber-400/30"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-stone-100">{cat.label_tr}</span>
                    <span className="font-mono text-xs text-stone-500">#{cat.axis_index}</span>
                  </div>
                  <p className="mt-1 text-xs text-stone-400">{cat.description}</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      <footer className="flex items-center justify-between border-t border-white/10 pt-6 text-xs text-stone-500">
        <span>Next.js · FastAPI · Supabase pgvector</span>
        <span>Basamak 2 — Walking Skeleton</span>
      </footer>
    </main>
  );
}
