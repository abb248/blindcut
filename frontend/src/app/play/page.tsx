import { PlaySessionClient } from "@/components/play/PlaySessionClient";
import type { PlayMode } from "@/lib/api";

export const dynamic = "force-dynamic";

interface PageProps {
  searchParams: Promise<{ mode?: string }>;
}

export default async function PlayPage({ searchParams }: PageProps) {
  const params = await searchParams;
  const raw = params.mode;
  const mode: PlayMode = raw === "quick" || raw === "deep" ? raw : "standard";

  return <PlaySessionClient mode={mode} />;
}
