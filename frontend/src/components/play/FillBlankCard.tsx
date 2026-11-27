"use client";

import { useState } from "react";

interface Props {
  before: string;
  after: string;
  placeholder: string;
  onSubmit: (text: string, editCount: number) => void;
}

export function FillBlankCard({ before, after, placeholder, onSubmit }: Props) {
  const [value, setValue] = useState("");
  const [backspaces, setBackspaces] = useState(0);

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = value.trim();
    if (!cleaned) return;
    onSubmit(cleaned, Math.floor(backspaces / 3));
  };

  return (
    <form onSubmit={handleFormSubmit} className="w-full space-y-8">
      <div className="space-y-2 text-center">
        <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
          Bilinçaltı Boşluğu
        </span>
        <p className="mx-auto max-w-2xl text-2xl leading-relaxed font-light text-stone-100 sm:text-3xl">
          {before}{" "}
          <span className="border-b-2 border-amber-400/80 px-2 font-medium text-amber-200">
            {value.trim() || "_____"}
          </span>{" "}
          {after}
        </p>
      </div>

      <div className="mx-auto flex max-w-lg flex-col gap-3 sm:flex-row">
        <input
          type="text"
          autoFocus
          maxLength={120}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Backspace") setBackspaces((c) => c + 1);
          }}
          placeholder={placeholder}
          className="flex-1 rounded-xl border border-white/15 bg-black/40 px-4 py-3.5 text-base text-stone-100 placeholder:text-stone-500 focus:border-amber-400 focus:outline-none"
        />
        <button
          type="submit"
          disabled={!value.trim()}
          className="rounded-xl bg-amber-400 px-6 py-3.5 text-sm font-semibold text-stone-950 transition hover:bg-amber-300 disabled:cursor-not-allowed disabled:opacity-40"
        >
          Gönder
        </button>
      </div>
    </form>
  );
}
