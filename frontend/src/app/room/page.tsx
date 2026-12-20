"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { createRoom, joinRoom, type PlayMode } from "@/lib/api";
import { getOrCreateAnonUserId } from "@/lib/signals";

export default function RoomLauncherPage() {
  const router = useRouter();
  const [name, setName] = useState("");
  const [mode, setMode] = useState<PlayMode>("quick");
  const [joinCode, setJoinCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const room = await createRoom({
        host_anon_id: getOrCreateAnonUserId(),
        display_name: name.trim(),
        mode,
      });
      router.push(`/room/${room.code}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create room");
      setBusy(false);
    }
  };

  const handleJoin = async (e: React.FormEvent) => {
    e.preventDefault();
    const clean = joinCode.trim().toUpperCase();
    if (!name.trim() || clean.length !== 4) return;
    setBusy(true);
    setError(null);
    try {
      await joinRoom(clean, {
        anon_user_id: getOrCreateAnonUserId(),
        display_name: name.trim(),
      });
      router.push(`/room/${clean}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not join room");
      setBusy(false);
    }
  };

  return (
    <main className="mx-auto flex min-h-screen max-w-3xl flex-col justify-between px-6 py-10">
      <header className="flex items-center justify-between border-b border-white/10 pb-5">
        <Link
          href="/"
          className="flex items-center gap-2 text-sm font-semibold tracking-[0.2em] text-stone-200 uppercase hover:text-amber-300"
        >
          <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
          Blindcut
        </Link>
        <span className="text-xs text-stone-400">Friend Room · Group Consensus</span>
      </header>

      <section className="my-10 space-y-8">
        <div className="space-y-2">
          <span className="text-[11px] tracking-[0.25em] text-amber-300/80 uppercase">
            Shared Vibe Map · Bridge Picks · Secret Veto
          </span>
          <h1 className="text-3xl font-semibold text-stone-100 sm:text-4xl">
            Everyone in a different mood? Find the shared film in 2 minutes.
          </h1>
          <p className="text-sm text-stone-300">
            Everyone secretly answers the same prompts on their phone. Blindcut surfaces bridge
            picks nobody hates — and gives every player one Secret Veto.
          </p>
        </div>

        <div>
          <label className="mb-2 block text-xs font-medium text-stone-300">Your Name in Room</label>
          <input
            type="text"
            maxLength={24}
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. Alex"
            className="w-full max-w-sm rounded-xl border border-white/15 bg-black/40 px-4 py-3 text-sm text-stone-100 focus:border-amber-400 focus:outline-none"
          />
        </div>

        {error && (
          <p className="rounded-xl border border-rose-500/30 bg-rose-950/30 px-4 py-3 text-xs text-rose-200">
            {error}
          </p>
        )}

        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
          <form
            onSubmit={handleCreate}
            className="space-y-4 rounded-2xl border border-amber-400/40 bg-amber-400/[0.06] p-6"
          >
            <h2 className="text-lg font-semibold text-stone-100">Create New Room</h2>
            <div className="flex gap-2">
              {(["quick", "standard", "deep"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setMode(m)}
                  className={`flex-1 rounded-lg border py-2 text-xs font-medium transition ${
                    mode === m
                      ? "border-amber-400 bg-amber-400/20 text-amber-100"
                      : "border-white/10 text-stone-300 hover:border-white/30"
                  }`}
                >
                  {m === "quick" ? "Quick (10)" : m === "standard" ? "Standard (16)" : "Deep (22)"}
                </button>
              ))}
            </div>
            <button
              type="submit"
              disabled={busy || !name.trim()}
              className="w-full rounded-xl bg-amber-400 py-3 text-sm font-semibold text-stone-950 transition hover:bg-amber-300 disabled:opacity-40"
            >
              {busy ? "Opening…" : "Open Lobby →"}
            </button>
          </form>

          <form
            onSubmit={handleJoin}
            className="space-y-4 rounded-2xl border border-white/15 bg-white/[0.03] p-6"
          >
            <h2 className="text-lg font-semibold text-stone-100">Join Existing Room</h2>
            <input
              type="text"
              maxLength={4}
              value={joinCode}
              onChange={(e) => setJoinCode(e.target.value.toUpperCase())}
              placeholder="4-letter code (e.g. K7M2)"
              className="w-full rounded-xl border border-white/15 bg-black/40 px-4 py-3 text-center font-mono text-lg tracking-[0.35em] text-amber-200 uppercase focus:border-amber-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={busy || !name.trim() || joinCode.trim().length !== 4}
              className="w-full rounded-xl border border-white/20 bg-white/10 py-3 text-sm font-semibold text-stone-100 transition hover:bg-white/20 disabled:opacity-40"
            >
              Join Room →
            </button>
          </form>
        </div>
      </section>

      <footer className="border-t border-white/10 pt-5 text-xs text-stone-400">
        4-letter lobby code · Up to 8 players · Secret Veto finale
      </footer>
    </main>
  );
}
