"use client";

import type { SignalItem } from "@/lib/api";
import { computeAtmosphereTheme } from "@/lib/signals";

interface Props {
  signals: SignalItem[];
}

export function AtmosphereBackdrop({ signals }: Props) {
  const theme = computeAtmosphereTheme(signals);

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 -z-10 overflow-hidden transition-colors duration-1000"
      style={{ backgroundColor: theme.baseBg }}
    >
      <div
        className="absolute -top-32 -left-24 h-[34rem] w-[34rem] rounded-full blur-[120px] transition-all duration-1000"
        style={{
          background: theme.primaryGlow,
          animation: `pulse ${theme.pulseSeconds}s ease-in-out infinite`,
        }}
      />
      <div
        className="absolute -right-24 -bottom-32 h-[30rem] w-[30rem] rounded-full blur-[130px] transition-all duration-1000"
        style={{
          background: theme.secondaryGlow,
          animation: `pulse ${(theme.pulseSeconds * 1.25).toFixed(1)}s ease-in-out infinite`,
        }}
      />
      <div
        className="absolute inset-0 opacity-[0.04]"
        style={{
          backgroundImage:
            "radial-gradient(rgba(255,255,255,0.6) 0.7px, transparent 0.7px)",
          backgroundSize: "18px 18px",
        }}
      />
    </div>
  );
}
