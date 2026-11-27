import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Blindcut — Subconscious Cinema Discovery",
  description:
    "Skip the endless scroll. Discover what your mood actually craves through subtle signals, micro-games, and explainable matching.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="tr">
      <body className="min-h-screen antialiased selection:bg-amber-400/30 selection:text-amber-100">
        {children}
      </body>
    </html>
  );
}
