import { RoomClient } from "@/components/room/RoomClient";

export const dynamic = "force-dynamic";

interface PageProps {
  params: Promise<{ code: string }>;
}

export default async function RoomCodePage({ params }: PageProps) {
  const { code } = await params;
  return <RoomClient code={code.toUpperCase()} />;
}
