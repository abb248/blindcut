"use client";

import { useState } from "react";

const MAX_FREE_TEXT_LENGTH = 600;

interface Props {
  before: string;
  after: string;
  placeholder: string;
  onSubmit: (text: string, editCount: number) => void;
}

/** FillBlankCard: supports up to 600 chars with a live counter and Enter-to-submit. */
export function FillBlankCard({ before, after, placeholder, onSubmit }: Props) {
  const [value, setValue] = useState("");
  const [backspaces, setBackspaces] = useState(0);

  const submitCleaned = () => {
    const cleaned = value.trim().slice(0, MAX_FREE_TEXT_LENGTH);
    if (!cleaned) return;
    onSubmit(cleaned, Math.floor(backspaces / 3));
  };

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    submitCleaned();
  };

  const previewText = value.trim()
    ? value.trim().length > 90
      ? `${value.trim().slice(0, 88)}...`
      : value.trim()
    : "_____";

  return (
    <form onSubmit={handleFormSubmit} className="w-full space-y-8">
      <div className="space-y-3 text-center">
        <span className="text-[11px] tracking-[0.25em] text-amber-300/80 uppercase">
          Subconscious Blank
        </span>
        <p className="mx-auto max-w-2xl text-2xl leading-relaxed font-light text-stone-100 sm:text-3xl">
          {before}{" "}
          <span className="border-b-2 border-amber-400/80 px-2 font-medium text-amber-200">
            {previewText}
          </span>
          {after === "." ? "." : ` ${after}`}
        </p>
      </div>

      <div className="mx-auto max-w-xl space-y-2.5">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          <textarea
            autoFocus
            rows={2}
            maxLength={MAX_FREE_TEXT_LENGTH}
            value={value}
            onChange={(e) => setValue(e.target.value.slice(0, MAX_FREE_TEXT_LENGTH))}
            onKeyDown={(e) => {
              if (e.key === "Backspace") setBackspaces((c) => c + 1);
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submitCleaned();
              }
            }}
            placeholder={placeholder}
            className="flex-1 resize-none rounded-xl border border-white/15 bg-black/45 px-4 py-3 text-base text-stone-100 placeholder:text-stone-400 focus:border-amber-400 focus:outline-none"
          />
          <button
            type="submit"
            disabled={!value.trim()}
            className="rounded-xl bg-amber-400 px-6 py-3.5 text-sm font-semibold text-stone-950 transition hover:bg-amber-300 disabled:cursor-not-allowed disabled:opacity-40 sm:self-stretch"
          >
            Submit
          </button>
        </div>

        <div className="flex items-center justify-between px-1 text-[11px] text-stone-400">
          <span>A single word works — or a full sentence.</span>
          <span className="font-mono">
            {value.length} / {MAX_FREE_TEXT_LENGTH}
          </span>
        </div>
      </div>
    </form>
  );
}
