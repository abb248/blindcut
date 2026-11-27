"use client";

import type { CompatibilityPair, VibeMap2DData } from "@/lib/api";

interface Props {
  map: VibeMap2DData;
  compatibility: {
    pairs: CompatibilityPair[];
    most_aligned: CompatibilityPair | null;
    most_opposite: CompatibilityPair | null;
  } | null;
  winningTitleId?: number | null;
}

export function VibeMap2D({ map, compatibility, winningTitleId }: Props) {
  const toSvg = (val: number) => 200 + val * 145;

  return (
    <div className="space-y-4 rounded-3xl border border-white/15 bg-black/50 p-5 backdrop-blur-md">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="text-[10px] tracking-[0.25em] text-amber-300/80 uppercase">
            2D SVD Ruh Hali Uzayı
          </span>
          <h3 className="text-base font-semibold text-stone-100">Grup Uyum &amp; Köprü Haritası</h3>
        </div>
        <div className="flex gap-3 text-[11px] text-stone-400">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-sky-400" /> Arkadaşlar
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rotate-45 bg-amber-400" /> Köprü Filmler
          </span>
        </div>
      </div>

      <div className="overflow-hidden rounded-2xl border border-white/10 bg-[#08090e]">
        <svg viewBox="0 0 400 400" className="mx-auto aspect-square w-full max-w-[360px]">
          {/* Subtle coordinate rings & crosshairs */}
          <circle cx="200" cy="200" r="145" fill="none" stroke="rgba(255,255,255,0.06)" />
          <circle cx="200" cy="200" r="80" fill="none" stroke="rgba(255,255,255,0.05)" strokeDasharray="3 4" />
          <line x1="20" y1="200" x2="380" y2="200" stroke="rgba(255,255,255,0.07)" />
          <line x1="200" y1="20" x2="200" y2="380" stroke="rgba(255,255,255,0.07)" />

          {/* Bridge candidate diamonds */}
          {map.candidates.map((c) => {
            const cx = toSvg(c.x);
            const cy = toSvg(-c.y);
            const isWin = winningTitleId === c.title_id;
            return (
              <g key={c.title_id}>
                <polygon
                  points={`${cx},${cy - 7} ${cx + 7},${cy} ${cx},${cy + 7} ${cx - 7},${cy}`}
                  fill={isWin ? "#34d399" : "#fbbf24"}
                  fillOpacity={isWin ? 0.95 : 0.8}
                  stroke="#0d0e12"
                  strokeWidth="1.5"
                />
                <text
                  x={cx}
                  y={cy + 18}
                  textAnchor="middle"
                  fontSize="9"
                  fill={isWin ? "#6ee7b7" : "#fde68a"}
                >
                  {c.title.length > 16 ? `${c.title.slice(0, 15)}…` : c.title}
                </text>
              </g>
            );
          })}

          {/* Friend member circles */}
          {map.members.map((m) => {
            const cx = toSvg(m.x);
            const cy = toSvg(-m.y);
            return (
              <g key={m.anon_user_id}>
                <circle cx={cx} cy={cy} r="13" fill="rgba(56,189,248,0.18)" />
                <circle cx={cx} cy={cy} r="6.5" fill="#38bdf8" stroke="#0b0c10" strokeWidth="2" />
                <text
                  x={cx}
                  y={cy - 12}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="600"
                  fill="#e0f2fe"
                >
                  {m.display_name}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {compatibility && (compatibility.most_aligned || compatibility.most_opposite) && (
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {compatibility.most_aligned && (
            <div className="rounded-xl border border-emerald-400/20 bg-emerald-400/5 px-3.5 py-2.5 text-xs text-emerald-200">
              <strong>En Uyumlu:</strong> {compatibility.most_aligned.member_a} &amp;{" "}
              {compatibility.most_aligned.member_b} (%{compatibility.most_aligned.compatibility_percent})
            </div>
          )}
          {compatibility.most_opposite &&
            compatibility.pairs.length > 0 && (
              <div className="rounded-xl border border-rose-400/20 bg-rose-400/5 px-3.5 py-2.5 text-xs text-rose-200">
                <strong>Zıt Kutuplar:</strong> {compatibility.most_opposite.member_a} &amp;{" "}
                {compatibility.most_opposite.member_b} (%{compatibility.most_opposite.compatibility_percent})
              </div>
            )}
        </div>
      )}
    </div>
  );
}
