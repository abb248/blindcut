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
    name: "Hızlı Kesim",
    meta: "6 etkileşim · ~1–2 dk",
    desc: "1 mikro-oyun, keskin refleksler ve hızlı doku seçimi.",
    recommended: false,
  },
  {
    id: "standard",
    name: "Standart Kesim",
    meta: "10 etkileşim · ~3 dk",
    desc: "8 eksenin tamamı + 2 mikro-oyun + bilinçaltı boşluk doldurma.",
    recommended: true,
  },
  {
    id: "deep",
    name: "Derin Kesim",
    meta: "15 etkileşim · ~5 dk",
    desc: "Çift katmanlı tutarlılık analizi + 3 mikro-oyun + tam derinlik.",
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
            ? `${health.database.titles_count} yapım · ${health.database.prompts_count ?? 0} soru · pgvector ${health.database.pgvector ?? "?"}`
            : "Backend bekleniyor"}
        </span>
      </header>

      <section className="my-10 space-y-8">
        <div className="space-y-4">
          <p className="text-xs tracking-[0.25em] text-amber-300/80 uppercase">
            Bilinçaltı Film &amp; Dizi Keşif Oyunu
          </p>
          <h1 className="text-4xl font-semibold tracking-tight text-stone-100 sm:text-5xl">
            Ne izleyeceğini sormuyoruz.
            <span className="block text-stone-400">Şu anki ruh halini okuyoruz.</span>
          </h1>
          <p className="max-w-2xl text-base leading-relaxed text-stone-400">
            Görsel dokular, gıcık sabır testleri, 2 saniyelik refleks ikilileri ve pasif karar
            süresi analiziyle filtre balonunu kır. Ne kadar vaktin olduğunu seç ve başla:
          </p>
          {pulse && pulse.session_count > 0 && (
            <div className="inline-flex flex-wrap items-center gap-2 rounded-full border border-amber-400/25 bg-amber-400/[0.06] px-4 py-1.5 text-xs text-amber-200/90">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-400" />
              <span>
                Kolektif Nabız ({pulse.session_count} tarama): Oyuncuların{" "}
                <strong>%{pulse.dominant_share_percent}</strong>&apos;i şu an{" "}
                <strong>{pulse.mood_phrase_tr}</strong> modunda.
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
                      Varsayılan
                    </span>
                  )}
                </div>
                <p className="font-mono text-xs text-amber-300/80">{m.meta}</p>
                <p className="text-xs leading-relaxed text-stone-400">{m.desc}</p>
              </div>
              <span className="mt-5 inline-flex items-center text-xs font-semibold text-stone-200 group-hover:text-amber-300">
                Başla →
              </span>
            </Link>
          ))}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-sky-400/30 bg-sky-400/[0.06] p-5">
          <div className="space-y-1">
            <span className="text-[10px] font-semibold tracking-[0.25em] text-sky-300 uppercase">
              Çok Oyunculu · Grup Uzlaşı Motoru
            </span>
            <h2 className="text-lg font-semibold text-stone-100">Arkadaş Ortamında mısınız?</h2>
            <p className="text-xs text-stone-400">
              4 haneli oda aç, herkes telefonundan çözsün — Pareto + Nash Sosyal Refah + 2D SVD
              Haritası + Gizli Veto ile 2 dakikada ortak filmi seçin.
            </p>
          </div>
          <Link
            href="/room"
            className="shrink-0 rounded-xl bg-sky-400 px-5 py-2.5 text-sm font-semibold text-stone-950 transition hover:bg-sky-300"
          >
            Arkadaş Odası Aç / Katıl →
          </Link>
        </div>

        {apiError ? (
          <div className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-4 text-sm text-rose-200">
            Backend API&apos;ye ulaşılamadı ({apiError}). FastAPI sunucusunu{" "}
            <code className="rounded bg-black/40 px-1.5 py-0.5">localhost:8000</code> üzerinde
            başlatıp sayfayı yenile.
          </div>
        ) : (
          <details className="rounded-2xl border border-white/10 bg-white/[0.02] p-4">
            <summary className="cursor-pointer text-xs font-semibold tracking-[0.2em] text-stone-400 uppercase">
              Analiz Edilen {categories.length} Psikolojik &amp; Sinematik Eksen
            </summary>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {categories.map((cat) => (
                <div
                  key={cat.id}
                  className="rounded-xl border border-white/10 bg-white/[0.03] p-3.5"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-medium text-stone-100">{cat.label_tr}</span>
                    <span className="font-mono text-xs text-stone-500">#{cat.axis_index}</span>
                  </div>
                  <p className="mt-1 text-xs text-stone-400">{cat.description}</p>
                </div>
              ))}
            </div>
          </details>
        )}
      </section>

      <footer className="flex items-center justify-between border-t border-white/10 pt-6 text-xs text-stone-500">
        <span>Next.js · FastAPI · Supabase pgvector</span>
        <span>Bayesian-Mahalanobis · IPS/MMR · Shapley XAI</span>
      </footer>
    </main>
  );
}
